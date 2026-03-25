package faceauth

import "context"

// Point は2D座標。
type Point struct {
	X, Y float32
}

// FaceBox は検出された顔の矩形領域と5点ランドマーク。
type FaceBox struct {
	X, Y, Width, Height float32
	Confidence          float32
	Landmarks           [5]Point // 左目, 右目, 鼻, 左口端, 右口端
}

// BestFaceBox は最も信頼度の高いFaceBoxを返す。boxesは空でないことが前提。
func BestFaceBox(boxes []FaceBox) FaceBox {
	best := boxes[0]
	for _, b := range boxes[1:] {
		if b.Confidence > best.Confidence {
			best = b
		}
	}
	return best
}

// FaceDetector は画像から顔を検出する。
type FaceDetector interface {
	Detect(ctx context.Context, imageJPEG []byte) ([]FaceBox, error)
}
