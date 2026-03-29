package faceauth

import (
	"math/rand/v2"
	"testing"
)

func BenchmarkBestFaceBox(b *testing.B) {
	boxes := make([]FaceBox, 10)
	for i := range boxes {
		boxes[i] = FaceBox{
			X: rand.Float32() * 100, Y: rand.Float32() * 100,
			Width: rand.Float32() * 50, Height: rand.Float32() * 50,
			Confidence: rand.Float32(),
		}
	}
	b.ResetTimer()
	for b.Loop() {
		bestFaceBox(boxes)
	}
}
