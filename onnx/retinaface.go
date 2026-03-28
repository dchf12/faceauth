package onnx

import (
	"context"
	"fmt"
	"image"
	"math"
	"slices"
	"sync"

	"github.com/dchf12/faceauth"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	retinaInputSize  = 640
	retinaConfThresh = 0.5
	retinaNMSThresh  = 0.4
	numAnchorsPerPos = 2
)

// SCRFD (buffalo_l/detection) のストライド別出力名。
var (
	scrfdStrides    = [3]int{8, 16, 32}
	scrfdScoreNames = [3]string{"448", "471", "494"}
	scrfdBoxNames   = [3]string{"451", "474", "497"}
	scrfdLmNames    = [3]string{"454", "477", "500"}
)

var _ faceauth.FaceDetector = (*retinaFaceDetector)(nil)

// retinaFaceDetector は入力テンソルを共有するため、
// muで推論を排他制御しスレッドセーフを保証する。
type retinaFaceDetector struct {
	mu      sync.Mutex
	session *ort.AdvancedSession
	input   *ort.Tensor[float32]
	scores  [3]*ort.Tensor[float32]
	boxes   [3]*ort.Tensor[float32]
	lms     [3]*ort.Tensor[float32]
	anchors [3][][2]float32
}

func anchorCount(stride int) int {
	feat := retinaInputSize / stride
	return feat * feat * numAnchorsPerPos
}

func generateAnchors(stride int) [][2]float32 {
	feat := retinaInputSize / stride
	anchors := make([][2]float32, 0, feat*feat*numAnchorsPerPos)
	for y := range feat {
		for x := range feat {
			cx := float32(x * stride)
			cy := float32(y * stride)
			for range numAnchorsPerPos {
				anchors = append(anchors, [2]float32{cx, cy})
			}
		}
	}
	return anchors
}

// NewDetector はSCRFD (InsightFace buffalo_l) ONNXモデルによる顔検出器を生成する。
func NewDetector(modelPath string) (faceauth.FaceDetector, error) {
	inputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 3, retinaInputSize, retinaInputSize))
	if err != nil {
		return nil, fmt.Errorf("create input tensor: %w", err)
	}

	var tensors []ort.ArbitraryTensor
	tensors = append(tensors, inputTensor)
	cleanup := func() {
		for _, t := range tensors {
			t.Destroy()
		}
	}

	var det retinaFaceDetector
	det.input = inputTensor

	var outputNames []string
	var outputTensors []ort.ArbitraryTensor

	for i := range scrfdStrides {
		n := int64(anchorCount(scrfdStrides[i]))
		t, err := ort.NewEmptyTensor[float32](ort.NewShape(n, 1))
		if err != nil {
			cleanup()
			return nil, fmt.Errorf("create scores[%d]: %w", i, err)
		}
		det.scores[i] = t
		tensors = append(tensors, t)
		outputNames = append(outputNames, scrfdScoreNames[i])
		outputTensors = append(outputTensors, t)
	}
	for i := range scrfdStrides {
		n := int64(anchorCount(scrfdStrides[i]))
		t, err := ort.NewEmptyTensor[float32](ort.NewShape(n, 4))
		if err != nil {
			cleanup()
			return nil, fmt.Errorf("create boxes[%d]: %w", i, err)
		}
		det.boxes[i] = t
		tensors = append(tensors, t)
		outputNames = append(outputNames, scrfdBoxNames[i])
		outputTensors = append(outputTensors, t)
	}
	for i := range scrfdStrides {
		n := int64(anchorCount(scrfdStrides[i]))
		t, err := ort.NewEmptyTensor[float32](ort.NewShape(n, 10))
		if err != nil {
			cleanup()
			return nil, fmt.Errorf("create lms[%d]: %w", i, err)
		}
		det.lms[i] = t
		tensors = append(tensors, t)
		outputNames = append(outputNames, scrfdLmNames[i])
		outputTensors = append(outputTensors, t)
	}

	for i, stride := range scrfdStrides {
		det.anchors[i] = generateAnchors(stride)
	}

	session, err := ort.NewAdvancedSession(modelPath,
		[]string{"input.1"},
		outputNames,
		[]ort.ArbitraryTensor{inputTensor},
		outputTensors,
		nil,
	)
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("create session: %w", err)
	}
	det.session = session

	return &det, nil
}

func (d *retinaFaceDetector) Detect(ctx context.Context, imageJPEG []byte) ([]faceauth.FaceBox, error) {
	img, err := decodeJPEG(imageJPEG)
	if err != nil {
		return nil, fmt.Errorf("decode jpeg: %w", err)
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	scale := preprocessSCRFD(img, d.input.GetData())

	if err := d.session.Run(); err != nil {
		return nil, fmt.Errorf("run inference: %w", err)
	}

	return d.postprocess(scale), nil
}

// Close はONNX Runtimeのネイティブリソースを解放する。
func (d *retinaFaceDetector) Close() error {
	d.session.Destroy()
	d.input.Destroy()
	for i := range d.scores {
		d.scores[i].Destroy()
		d.boxes[i].Destroy()
		d.lms[i].Destroy()
	}
	return nil
}

func preprocessSCRFD(img image.Image, dst []float32) float64 {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()

	scaleX := float64(retinaInputSize) / float64(w)
	scaleY := float64(retinaInputSize) / float64(h)
	scale := math.Min(scaleX, scaleY)

	newW := int(float64(w) * scale)
	newH := int(float64(h) * scale)

	channelSize := retinaInputSize * retinaInputSize
	for i := range dst[:3*channelSize] {
		dst[i] = 0
	}

	for y := range newH {
		srcY := int(float64(y) / scale)
		for x := range newW {
			srcX := int(float64(x) / scale)
			r, g, b, _ := img.At(bounds.Min.X+srcX, bounds.Min.Y+srcY).RGBA()
			idx := y*retinaInputSize + x
			dst[0*channelSize+idx] = (float32(r>>8) - 127.5) / 128.0
			dst[1*channelSize+idx] = (float32(g>>8) - 127.5) / 128.0
			dst[2*channelSize+idx] = (float32(b>>8) - 127.5) / 128.0
		}
	}

	return scale
}

func (d *retinaFaceDetector) postprocess(scale float64) []faceauth.FaceBox {
	var results []faceauth.FaceBox
	invScale := float32(1.0 / scale)

	for i, stride := range scrfdStrides {
		scoresData := d.scores[i].GetData()
		boxesData := d.boxes[i].GetData()
		lmsData := d.lms[i].GetData()
		anchors := d.anchors[i]
		s := float32(stride)

		for j := range len(anchors) {
			conf := scoresData[j]
			if conf < retinaConfThresh {
				continue
			}

			cx, cy := anchors[j][0], anchors[j][1]

			x1 := (cx - boxesData[j*4+0]*s) * invScale
			y1 := (cy - boxesData[j*4+1]*s) * invScale
			x2 := (cx + boxesData[j*4+2]*s) * invScale
			y2 := (cy + boxesData[j*4+3]*s) * invScale

			var lms [5]faceauth.Point
			for k := range 5 {
				lms[k] = faceauth.Point{
					X: (cx + lmsData[j*10+k*2]*s) * invScale,
					Y: (cy + lmsData[j*10+k*2+1]*s) * invScale,
				}
			}

			results = append(results, faceauth.FaceBox{
				X: x1, Y: y1,
				Width:      x2 - x1,
				Height:     y2 - y1,
				Confidence: conf,
				Landmarks:  lms,
			})
		}
	}

	return nms(results, retinaNMSThresh)
}

func nms(boxes []faceauth.FaceBox, threshold float32) []faceauth.FaceBox {
	if len(boxes) == 0 {
		return nil
	}

	slices.SortFunc(boxes, func(a, b faceauth.FaceBox) int {
		if a.Confidence > b.Confidence {
			return -1
		}
		if a.Confidence < b.Confidence {
			return 1
		}
		return 0
	})

	var keep []faceauth.FaceBox
	suppressed := make([]bool, len(boxes))

	for i := range boxes {
		if suppressed[i] {
			continue
		}
		keep = append(keep, boxes[i])
		for j := i + 1; j < len(boxes); j++ {
			if suppressed[j] {
				continue
			}
			if iou(boxes[i], boxes[j]) > threshold {
				suppressed[j] = true
			}
		}
	}
	return keep
}

func iou(a, b faceauth.FaceBox) float32 {
	x1 := max(a.X, b.X)
	y1 := max(a.Y, b.Y)
	x2 := min(a.X+a.Width, b.X+b.Width)
	y2 := min(a.Y+a.Height, b.Y+b.Height)

	if x2 <= x1 || y2 <= y1 {
		return 0
	}

	intersection := (x2 - x1) * (y2 - y1)
	areaA := a.Width * a.Height
	areaB := b.Width * b.Height
	return intersection / (areaA + areaB - intersection)
}
