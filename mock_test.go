package faceauth

import "context"

// --- mockDetector ---

type mockDetector struct {
	detectFunc func(ctx context.Context, imageJPEG []byte) ([]FaceBox, error)
}

func (m *mockDetector) Detect(ctx context.Context, imageJPEG []byte) ([]FaceBox, error) {
	return m.detectFunc(ctx, imageJPEG)
}

// --- mockRecognizer ---

type mockRecognizer struct {
	extractFunc func(ctx context.Context, imageJPEG []byte, box FaceBox) (FaceEmbedding, error)
}

func (m *mockRecognizer) Extract(ctx context.Context, imageJPEG []byte, box FaceBox) (FaceEmbedding, error) {
	return m.extractFunc(ctx, imageJPEG, box)
}

// --- mockLivenessChecker ---

type mockLivenessChecker struct {
	checkFunc func(ctx context.Context, frames []LivenessFrame) (LivenessResult, error)
}

func (m *mockLivenessChecker) Check(ctx context.Context, frames []LivenessFrame) (LivenessResult, error) {
	return m.checkFunc(ctx, frames)
}

// --- mockEncryptor ---

type mockEncryptor struct {
	encryptFunc func(plaintext []byte) (ciphertext, iv []byte, err error)
	decryptFunc func(ciphertext, iv []byte) (plaintext []byte, err error)
}

func (m *mockEncryptor) Encrypt(plaintext []byte) (ciphertext, iv []byte, err error) {
	return m.encryptFunc(plaintext)
}

func (m *mockEncryptor) Decrypt(ciphertext, iv []byte) (plaintext []byte, err error) {
	return m.decryptFunc(ciphertext, iv)
}

// --- mockRepo ---

type mockRepo struct {
	saveFunc       func(ctx context.Context, tpl FaceTemplate) error
	findByUserFunc func(ctx context.Context, userID string) (*FaceTemplate, error)
	deleteFunc     func(ctx context.Context, userID string) error
}

func (m *mockRepo) Save(ctx context.Context, tpl FaceTemplate) error {
	return m.saveFunc(ctx, tpl)
}

func (m *mockRepo) FindByUserID(ctx context.Context, userID string) (*FaceTemplate, error) {
	return m.findByUserFunc(ctx, userID)
}

func (m *mockRepo) Delete(ctx context.Context, userID string) error {
	return m.deleteFunc(ctx, userID)
}

// --- helpers ---

func singleFaceBox() []FaceBox {
	return []FaceBox{{X: 10, Y: 10, Width: 100, Height: 100, Confidence: 0.99}}
}

func fakeEmbedding(val float32) FaceEmbedding {
	emb := make(FaceEmbedding, EmbeddingDim)
	for i := range emb {
		emb[i] = val
	}
	return L2Normalize(emb)
}

// passthroughEncryptor はplaintextをそのままciphertextとして返す（テスト用）。
func passthroughEncryptor() *mockEncryptor {
	return &mockEncryptor{
		encryptFunc: func(plaintext []byte) ([]byte, []byte, error) {
			return plaintext, []byte("iv"), nil
		},
		decryptFunc: func(ciphertext, iv []byte) ([]byte, error) {
			return ciphertext, nil
		},
	}
}
