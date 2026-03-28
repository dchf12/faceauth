package faceauth

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestVerifier_Verify(t *testing.T) {
	t.Parallel()

	registeredEmb := fakeEmbedding(0.1)
	registeredBytes := registeredEmb.ToBytes()
	registeredTpl := &FaceTemplate{
		UserID:          "user1",
		EmbeddingCipher: registeredBytes,
		IV:              []byte("iv"),
	}

	tests := map[string]struct {
		detector   *mockDetector
		recognizer *mockRecognizer
		liveness   *mockLivenessChecker
		encryptor  *mockEncryptor
		repo       *mockRepo
		frames     [][]byte
		wantStatus MatchStatus
		wantErr    error
	}{
		"match: same embedding": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return registeredEmb, nil
				},
			},
			liveness: &mockLivenessChecker{
				checkFunc: func(_ context.Context, _ []LivenessFrame) (LivenessResult, error) {
					return LivenessResult{IsLive: true, Confidence: 1.0, Reason: LivenessReasonOK}, nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo: &mockRepo{
				findByUserFunc: func(_ context.Context, _ string) (*FaceTemplate, error) {
					return registeredTpl, nil
				},
			},
			frames:     [][]byte{[]byte("f1"), []byte("f2"), []byte("f3")},
			wantStatus: MatchStatusMatch,
		},
		"non match: different embedding": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					// 異なるembedding: 奇数次元を反転
					emb := make(FaceEmbedding, EmbeddingDim)
					for i := range emb {
						if i%2 == 0 {
							emb[i] = 0.1
						} else {
							emb[i] = -0.1
						}
					}
					return L2Normalize(emb), nil
				},
			},
			liveness: &mockLivenessChecker{
				checkFunc: func(_ context.Context, _ []LivenessFrame) (LivenessResult, error) {
					return LivenessResult{IsLive: true, Confidence: 1.0, Reason: LivenessReasonOK}, nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo: &mockRepo{
				findByUserFunc: func(_ context.Context, _ string) (*FaceTemplate, error) {
					return registeredTpl, nil
				},
			},
			frames:     [][]byte{[]byte("f1"), []byte("f2"), []byte("f3")},
			wantStatus: MatchStatusNonMatch,
		},
		"liveness fail": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return registeredEmb, nil
				},
			},
			liveness: &mockLivenessChecker{
				checkFunc: func(_ context.Context, _ []LivenessFrame) (LivenessResult, error) {
					return LivenessResult{IsLive: false, Confidence: 0, Reason: LivenessReasonFail}, nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo:      &mockRepo{},
			frames:    [][]byte{[]byte("f1"), []byte("f2"), []byte("f3")},
			wantStatus: MatchStatusLivenessFail,
		},
		"insufficient frames from liveness": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return registeredEmb, nil
				},
			},
			liveness: &mockLivenessChecker{
				checkFunc: func(_ context.Context, _ []LivenessFrame) (LivenessResult, error) {
					return LivenessResult{IsLive: false, Reason: LivenessReasonInsufficientFrames}, nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo:      &mockRepo{},
			frames:    [][]byte{[]byte("f1")},
			wantStatus: MatchStatusNoFace,
		},
		"no face in any frame": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return nil, nil // no faces
				},
			},
			recognizer: &mockRecognizer{},
			liveness: &mockLivenessChecker{
				checkFunc: func(_ context.Context, frames []LivenessFrame) (LivenessResult, error) {
					return LivenessResult{IsLive: false, Reason: LivenessReasonInsufficientFrames}, nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo:      &mockRepo{},
			frames:    [][]byte{[]byte("f1"), []byte("f2"), []byte("f3")},
			wantStatus: MatchStatusNoFace,
		},
		"template not registered": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return registeredEmb, nil
				},
			},
			liveness: &mockLivenessChecker{
				checkFunc: func(_ context.Context, _ []LivenessFrame) (LivenessResult, error) {
					return LivenessResult{IsLive: true, Confidence: 1.0, Reason: LivenessReasonOK}, nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo: &mockRepo{
				findByUserFunc: func(_ context.Context, _ string) (*FaceTemplate, error) {
					return nil, nil
				},
			},
			frames:  [][]byte{[]byte("f1"), []byte("f2"), []byte("f3")},
			wantErr: ErrTemplateNotRegistered,
		},
		"not available": {
			wantErr: ErrNotAvailable,
			frames:  [][]byte{[]byte("f1")},
		},
	}

	for name, test := range tests {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			var detector FaceDetector
			var recognizer FaceRecognizer
			if test.detector != nil {
				detector = test.detector
			}
			if test.recognizer != nil {
				recognizer = test.recognizer
			}

			v := NewVerifier(test.repo, detector, recognizer, test.liveness, test.encryptor, DefaultConfig())
			result, err := v.Verify(context.Background(), "user1", test.frames)

			if test.wantErr != nil {
				if !errors.Is(err, test.wantErr) {
					t.Fatalf("got err=%v, want %v", err, test.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if result.Status != test.wantStatus {
				t.Fatalf("got status=%q, want %q", result.Status, test.wantStatus)
			}
		})
	}
}

func TestVerifier_ThresholdBoundary(t *testing.T) {
	t.Parallel()

	// テスト: 閾値境界での判定
	tests := map[string]struct {
		successThreshold float32
		unclearThreshold float32
		similarity       float32
		wantStatus       MatchStatus
	}{
		"exactly at success threshold": {
			successThreshold: 0.45,
			unclearThreshold: 0.35,
			similarity:       0.45,
			wantStatus:       MatchStatusMatch,
		},
		"just below success threshold": {
			successThreshold: 0.45,
			unclearThreshold: 0.35,
			similarity:       0.44,
			wantStatus:       MatchStatusLowConfidence,
		},
		"exactly at unclear threshold": {
			successThreshold: 0.45,
			unclearThreshold: 0.35,
			similarity:       0.35,
			wantStatus:       MatchStatusLowConfidence,
		},
		"below unclear threshold": {
			successThreshold: 0.45,
			unclearThreshold: 0.35,
			similarity:       0.34,
			wantStatus:       MatchStatusNonMatch,
		},
	}

	for name, test := range tests {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			cfg := Config{
				SimilarityThresholdSuccess: test.successThreshold,
				SimilarityThresholdUnclear: test.unclearThreshold,
			}
			v := &Verifier{cfg: cfg.withDefaults()}
			// evaluateSimilarity に直接渡す（registeredEmb = unit vector, probeEmb は similarity を再現）
			// probeはL2正規化されるため、正規化後のcosine similarityが目標値になるよう構成する。
			// registered = [1, 0, ...], probe = [s, sqrt(1-s²), 0, ...] → L2正規化後もnorm=1 → cos = s
			registered := make(FaceEmbedding, EmbeddingDim)
			registered[0] = 1.0

			probe := make(FaceEmbedding, EmbeddingDim)
			probe[0] = test.similarity
			probe[1] = float32(math.Sqrt(1.0 - float64(test.similarity)*float64(test.similarity)))

			frames := []LivenessFrame{{Embedding: probe}}
			result := v.evaluateSimilarity(registered, frames)

			if result.Status != test.wantStatus {
				t.Fatalf("similarity=%.2f: got status=%q, want %q", test.similarity, result.Status, test.wantStatus)
			}
		})
	}
}
