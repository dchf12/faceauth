package faceauth

import "context"

// FaceRecognizer は顔領域からL2正規化済みembeddingを抽出する。
type FaceRecognizer interface {
	Extract(ctx context.Context, imageJPEG []byte, box FaceBox) (FaceEmbedding, error)
}
