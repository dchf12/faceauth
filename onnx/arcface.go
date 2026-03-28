package onnx

import (
	"context"
	"fmt"
	"image"
	"math"
	"sync"

	"github.com/dchf12/faceauth"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	arcfaceInputSize = 112
)

var _ faceauth.FaceRecognizer = (*arcFaceRecognizer)(nil)

// arcFaceRecognizer は入力テンソルを共有するため、
// muで推論を排他制御しスレッドセーフを保証する。
type arcFaceRecognizer struct {
	mu      sync.Mutex
	session *ort.AdvancedSession
	input   *ort.Tensor[float32]
	output  *ort.Tensor[float32]
}

// NewRecognizer はArcFace ONNXモデルによる顔認識器を生成する。
func NewRecognizer(modelPath string) (faceauth.FaceRecognizer, error) {
	inputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 3, arcfaceInputSize, arcfaceInputSize))
	if err != nil {
		return nil, fmt.Errorf("create input tensor: %w", err)
	}

	outputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, faceauth.EmbeddingDim))
	if err != nil {
		inputTensor.Destroy()
		return nil, fmt.Errorf("create output tensor: %w", err)
	}

	session, err := ort.NewAdvancedSession(modelPath,
		[]string{"input.1"},
		[]string{"683"},
		[]ort.ArbitraryTensor{inputTensor},
		[]ort.ArbitraryTensor{outputTensor},
		nil,
	)
	if err != nil {
		inputTensor.Destroy()
		outputTensor.Destroy()
		return nil, fmt.Errorf("create session: %w", err)
	}

	return &arcFaceRecognizer{
		session: session,
		input:   inputTensor,
		output:  outputTensor,
	}, nil
}

func (r *arcFaceRecognizer) Extract(ctx context.Context, imageJPEG []byte, box faceauth.FaceBox) (faceauth.FaceEmbedding, error) {
	img, err := decodeJPEG(imageJPEG)
	if err != nil {
		return nil, fmt.Errorf("decode jpeg: %w", err)
	}

	cropped := cropFace(img, box)

	r.mu.Lock()
	defer r.mu.Unlock()

	preprocessArcFace(cropped, r.input.GetData())

	if err := r.session.Run(); err != nil {
		return nil, fmt.Errorf("run inference: %w", err)
	}

	embedding := make(faceauth.FaceEmbedding, faceauth.EmbeddingDim)
	copy(embedding, r.output.GetData())

	l2Normalize(embedding)
	return embedding, nil
}

// Close はONNX Runtimeのネイティブリソースを解放する。
func (r *arcFaceRecognizer) Close() error {
	r.session.Destroy()
	r.input.Destroy()
	r.output.Destroy()
	return nil
}

func cropFace(img image.Image, box faceauth.FaceBox) image.Image {
	bounds := img.Bounds()
	x0 := clampInt(int(box.X), bounds.Min.X, bounds.Max.X)
	y0 := clampInt(int(box.Y), bounds.Min.Y, bounds.Max.Y)
	x1 := clampInt(int(box.X+box.Width), bounds.Min.X, bounds.Max.X)
	y1 := clampInt(int(box.Y+box.Height), bounds.Min.Y, bounds.Max.Y)

	type subImager interface {
		SubImage(r image.Rectangle) image.Image
	}
	if si, ok := img.(subImager); ok {
		return si.SubImage(image.Rect(x0, y0, x1, y1))
	}
	return img
}

func preprocessArcFace(img image.Image, dst []float32) {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()

	scaleX := float64(arcfaceInputSize) / float64(w)
	scaleY := float64(arcfaceInputSize) / float64(h)
	scale := math.Min(scaleX, scaleY)

	newW := int(float64(w) * scale)
	newH := int(float64(h) * scale)

	channelSize := arcfaceInputSize * arcfaceInputSize
	for i := range dst[:3*channelSize] {
		dst[i] = 0
	}

	for y := range newH {
		srcY := int(float64(y) / scale)
		for x := range newW {
			srcX := int(float64(x) / scale)
			r, g, b, _ := img.At(bounds.Min.X+srcX, bounds.Min.Y+srcY).RGBA()
			idx := y*arcfaceInputSize + x
			// InsightFace ArcFace: (pixel - 127.5) / 127.5, RGB order
			dst[0*channelSize+idx] = (float32(r>>8) - 127.5) / 127.5
			dst[1*channelSize+idx] = (float32(g>>8) - 127.5) / 127.5
			dst[2*channelSize+idx] = (float32(b>>8) - 127.5) / 127.5
		}
	}
}

// l2Normalize はembeddingをインプレースでL2正規化する。
func l2Normalize(emb faceauth.FaceEmbedding) {
	var norm float64
	for _, v := range emb {
		norm += float64(v) * float64(v)
	}
	norm = math.Sqrt(norm)
	if norm < 1e-10 {
		return
	}
	for i := range emb {
		emb[i] = float32(float64(emb[i]) / norm)
	}
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
