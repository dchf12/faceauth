package faceauth

import "time"

// FaceTemplate は暗号化された顔特徴量テンプレート。
type FaceTemplate struct {
	UserID          string
	EmbeddingCipher []byte
	IV              []byte
	ModelVersion    string
	CreatedAt       time.Time
	UpdatedAt       time.Time
}

// WithEmbedding は暗号化データを差し替えた新しいFaceTemplateを返す。
func (f FaceTemplate) WithEmbedding(cipher, iv []byte) FaceTemplate {
	return FaceTemplate{
		UserID:          f.UserID,
		EmbeddingCipher: cipher,
		IV:              iv,
		ModelVersion:    f.ModelVersion,
		CreatedAt:       f.CreatedAt,
		UpdatedAt:       time.Now(),
	}
}
