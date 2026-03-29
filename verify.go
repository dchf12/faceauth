package faceauth

import (
	"context"
	"fmt"
	"time"
)

// Verifier は登録済みテンプレートに対する顔照合を行う。
type Verifier struct {
	repo       FaceTemplateRepo
	detector   FaceDetector
	recognizer FaceRecognizer
	liveness   LivenessChecker
	encryptor  Encryptor
	cfg        Config
}

// NewVerifier はVerifierを生成する。
func NewVerifier(
	repo FaceTemplateRepo,
	detector FaceDetector,
	recognizer FaceRecognizer,
	liveness LivenessChecker,
	encryptor Encryptor,
	cfg Config,
) *Verifier {
	return &Verifier{
		repo:       repo,
		detector:   detector,
		recognizer: recognizer,
		liveness:   liveness,
		encryptor:  encryptor,
		cfg:        cfg.withDefaults(),
	}
}

// IsAvailable はONNXモデルがロード済みで顔照合が使用可能かを返す。
func (v *Verifier) IsAvailable() bool {
	return v.detector != nil && v.recognizer != nil
}

// Verify はフレーム群からライブネス検出・顔照合を実行し、MatchResultを返す。
// ロックアウト、チャレンジ管理、監査ログは呼び出し元の責務。
func (v *Verifier) Verify(ctx context.Context, userID string, frames [][]byte) (MatchResult, error) {
	if v.detector == nil || v.recognizer == nil {
		return MatchResult{}, fmt.Errorf("%w: ONNX models not loaded", ErrNotAvailable)
	}

	// フレームから顔検出・embedding抽出
	livenessFrames, err := v.extractLivenessFrames(ctx, frames)
	if err != nil {
		return MatchResult{}, err
	}

	// ライブネスチェック
	livenessResult, err := v.liveness.Check(ctx, livenessFrames)
	if err != nil {
		return MatchResult{}, fmt.Errorf("liveness check: %w", err)
	}
	if !livenessResult.IsLive {
		status := MatchStatusLivenessFail
		if livenessResult.Reason == LivenessReasonInsufficientFrames {
			status = MatchStatusNoFace
		}
		return MatchResult{
			Status:     status,
			LiveFrames: len(livenessFrames),
		}, nil
	}

	// 登録テンプレート取得 + 復号
	tpl, err := v.repo.FindByUserID(ctx, userID)
	if err != nil {
		return MatchResult{}, fmt.Errorf("find template: %w", err)
	}
	if tpl == nil {
		return MatchResult{}, fmt.Errorf("%w: userID=%s", ErrTemplateNotRegistered, userID)
	}

	plainEmb, err := v.encryptor.Decrypt(tpl.EmbeddingCipher, tpl.IV)
	if err != nil {
		return MatchResult{}, fmt.Errorf("decrypt template: %w", err)
	}

	return v.evaluateSimilarity(EmbeddingFromBytes(plainEmb), livenessFrames), nil
}

func (v *Verifier) extractLivenessFrames(ctx context.Context, frames [][]byte) ([]LivenessFrame, error) {
	livenessFrames := make([]LivenessFrame, 0, len(frames))
	for _, frame := range frames {
		boxes, err := v.detector.Detect(ctx, frame)
		if err != nil {
			return nil, fmt.Errorf("detect face: %w", err)
		}
		if len(boxes) == 0 {
			continue
		}

		best := bestFaceBox(boxes)

		emb, err := v.recognizer.Extract(ctx, frame, best)
		if err != nil {
			return nil, fmt.Errorf("extract embedding: %w", err)
		}

		livenessFrames = append(livenessFrames, LivenessFrame{
			Image:     frame,
			Embedding: emb,
			Timestamp: time.Now(),
		})
	}
	return livenessFrames, nil
}

// evaluateSimilarity は登録embeddingとprobeの類似度を評価する。
// Enrollと同様に全フレームのembeddingを平均化＋L2正規化してprobeとする。
func (v *Verifier) evaluateSimilarity(registeredEmb FaceEmbedding, livenessFrames []LivenessFrame) MatchResult {
	if len(livenessFrames) == 0 {
		return MatchResult{Status: MatchStatusNoFace}
	}

	embeddings := make([]FaceEmbedding, len(livenessFrames))
	_ = embeddings[len(livenessFrames)-1]
	for i, f := range livenessFrames {
		embeddings[i] = f.Embedding
	}
	probeEmb := L2Normalize(Average(embeddings))
	similarity := CosineSimilarity(probeEmb, registeredEmb)
	score := float64(similarity)

	switch {
	case similarity >= v.cfg.SimilarityThresholdSuccess:
		return MatchResult{Status: MatchStatusMatch, Score: &score, LiveFrames: len(livenessFrames)}
	case similarity >= v.cfg.SimilarityThresholdUnclear:
		return MatchResult{Status: MatchStatusLowConfidence, Score: &score, LiveFrames: len(livenessFrames)}
	default:
		return MatchResult{Status: MatchStatusNonMatch, Score: &score, LiveFrames: len(livenessFrames)}
	}
}
