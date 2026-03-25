package faceauth

import (
	"context"
	"fmt"
	"time"
)

// Enroller は顔テンプレートの登録を行う。
type Enroller struct {
	repo       FaceTemplateRepo
	detector   FaceDetector
	recognizer FaceRecognizer
	encryptor  Encryptor
	cfg        Config
}

// NewEnroller はEnrollerを生成する。
func NewEnroller(
	repo FaceTemplateRepo,
	detector FaceDetector,
	recognizer FaceRecognizer,
	encryptor Encryptor,
	cfg Config,
) *Enroller {
	return &Enroller{
		repo:       repo,
		detector:   detector,
		recognizer: recognizer,
		encryptor:  encryptor,
		cfg:        cfg.withDefaults(),
	}
}

// IsAvailable はONNXモデルがロード済みで顔登録が使用可能かを返す。
func (e *Enroller) IsAvailable() bool {
	return e.detector != nil && e.recognizer != nil
}

// Enroll は複数フレームから顔embeddingを抽出し、平均化して暗号化・保存する。
func (e *Enroller) Enroll(ctx context.Context, userID string, frames [][]byte) error {
	if e.detector == nil || e.recognizer == nil {
		return fmt.Errorf("%w: ONNX models not loaded", ErrNotAvailable)
	}
	if len(frames) < e.cfg.MinEnrollFrames {
		return fmt.Errorf("%w: got=%d need>=%d", ErrInsufficientFrames, len(frames), e.cfg.MinEnrollFrames)
	}

	var embeddings []FaceEmbedding

	for i, frame := range frames {
		boxes, err := e.detector.Detect(ctx, frame)
		if err != nil {
			return fmt.Errorf("detect face (frame %d): %w", i, err)
		}
		if len(boxes) == 0 {
			return fmt.Errorf("%w: frame=%d", ErrNoFaceDetected, i)
		}

		best := BestFaceBox(boxes)

		emb, err := e.recognizer.Extract(ctx, frame, best)
		if err != nil {
			return fmt.Errorf("extract embedding (frame %d): %w", i, err)
		}
		embeddings = append(embeddings, emb)
	}

	averaged := Average(embeddings)
	// ArcFace出力は個別にL2正規化済みだが、平均化で単位ノルムが崩れるため再正規化が必要
	normalized := L2Normalize(averaged)

	embBytes := normalized.ToBytes()
	ciphertext, iv, err := e.encryptor.Encrypt(embBytes)
	if err != nil {
		return fmt.Errorf("encrypt embedding: %w", err)
	}

	tpl := FaceTemplate{
		UserID:          userID,
		EmbeddingCipher: ciphertext,
		IV:              iv,
		ModelVersion:    e.cfg.ModelVersion,
		CreatedAt:       time.Now(),
		UpdatedAt:       time.Now(),
	}
	if err := e.repo.Save(ctx, tpl); err != nil {
		return fmt.Errorf("save face template: %w", err)
	}

	return nil
}
