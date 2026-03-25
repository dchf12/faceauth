package faceauth

import (
	"context"
	"errors"
	"testing"
)

func TestEnroller_Enroll(t *testing.T) {
	t.Parallel()

	tests := map[string]struct {
		detector   *mockDetector
		recognizer *mockRecognizer
		encryptor  *mockEncryptor
		repo       *mockRepo
		frames     [][]byte
		wantErr    error
	}{
		"success with single frame": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return fakeEmbedding(0.1), nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo: &mockRepo{
				saveFunc: func(_ context.Context, _ FaceTemplate) error { return nil },
			},
			frames: [][]byte{[]byte("frame1")},
		},
		"success with multiple frames": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return fakeEmbedding(0.1), nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo: &mockRepo{
				saveFunc: func(_ context.Context, _ FaceTemplate) error { return nil },
			},
			frames: [][]byte{[]byte("f1"), []byte("f2"), []byte("f3")},
		},
		"insufficient frames": {
			detector:   &mockDetector{},
			recognizer: &mockRecognizer{},
			encryptor:  passthroughEncryptor(),
			repo:       &mockRepo{},
			frames:     [][]byte{},
			wantErr:    ErrInsufficientFrames,
		},
		"no face detected": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return nil, nil
				},
			},
			recognizer: &mockRecognizer{},
			encryptor:  passthroughEncryptor(),
			repo:       &mockRepo{},
			frames:     [][]byte{[]byte("frame1")},
			wantErr:    ErrNoFaceDetected,
		},
		"detector error": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return nil, errors.New("detector failed")
				},
			},
			recognizer: &mockRecognizer{},
			encryptor:  passthroughEncryptor(),
			repo:       &mockRepo{},
			frames:     [][]byte{[]byte("frame1")},
			wantErr:    nil, // generic error, not sentinel
		},
		"recognizer error": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return nil, errors.New("recognizer failed")
				},
			},
			encryptor: passthroughEncryptor(),
			repo:      &mockRepo{},
			frames:    [][]byte{[]byte("frame1")},
		},
		"encrypt error": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return fakeEmbedding(0.1), nil
				},
			},
			encryptor: &mockEncryptor{
				encryptFunc: func(_ []byte) ([]byte, []byte, error) {
					return nil, nil, errors.New("encrypt failed")
				},
			},
			repo:   &mockRepo{},
			frames: [][]byte{[]byte("frame1")},
		},
		"repo save error": {
			detector: &mockDetector{
				detectFunc: func(_ context.Context, _ []byte) ([]FaceBox, error) {
					return singleFaceBox(), nil
				},
			},
			recognizer: &mockRecognizer{
				extractFunc: func(_ context.Context, _ []byte, _ FaceBox) (FaceEmbedding, error) {
					return fakeEmbedding(0.1), nil
				},
			},
			encryptor: passthroughEncryptor(),
			repo: &mockRepo{
				saveFunc: func(_ context.Context, _ FaceTemplate) error {
					return errors.New("save failed")
				},
			},
			frames: [][]byte{[]byte("frame1")},
		},
	}

	for name, test := range tests {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			e := NewEnroller(test.repo, test.detector, test.recognizer, test.encryptor, DefaultConfig())
			err := e.Enroll(context.Background(), "user1", test.frames)
			if test.wantErr != nil {
				if !errors.Is(err, test.wantErr) {
					t.Fatalf("got err=%v, want %v", err, test.wantErr)
				}
				return
			}
			if name == "success with single frame" || name == "success with multiple frames" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			// error cases without sentinel
			if err == nil {
				t.Fatal("expected error, got nil")
			}
		})
	}
}

func TestEnroller_IsAvailable(t *testing.T) {
	t.Parallel()
	tests := map[string]struct {
		detector   FaceDetector
		recognizer FaceRecognizer
		want       bool
	}{
		"both present": {
			detector:   &mockDetector{},
			recognizer: &mockRecognizer{},
			want:       true,
		},
		"detector nil": {
			detector:   nil,
			recognizer: &mockRecognizer{},
			want:       false,
		},
		"recognizer nil": {
			detector:   &mockDetector{},
			recognizer: nil,
			want:       false,
		},
		"both nil": {
			want: false,
		},
	}

	for name, test := range tests {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			e := NewEnroller(nil, test.detector, test.recognizer, nil, DefaultConfig())
			if got := e.IsAvailable(); got != test.want {
				t.Fatalf("IsAvailable() = %v, want %v", got, test.want)
			}
		})
	}
}

func TestEnroller_NotAvailable(t *testing.T) {
	t.Parallel()
	e := NewEnroller(nil, nil, nil, nil, DefaultConfig())
	err := e.Enroll(context.Background(), "user1", [][]byte{[]byte("frame")})
	if !errors.Is(err, ErrNotAvailable) {
		t.Fatalf("got err=%v, want %v", err, ErrNotAvailable)
	}
}

func TestEmbeddingRoundtrip(t *testing.T) {
	t.Parallel()
	emb := fakeEmbedding(0.5)
	data := emb.ToBytes()
	restored := EmbeddingFromBytes(data)

	if len(restored) != len(emb) {
		t.Fatalf("length mismatch: got %d, want %d", len(restored), len(emb))
	}
	for i := range emb {
		if emb[i] != restored[i] {
			t.Fatalf("mismatch at index %d: got %f, want %f", i, restored[i], emb[i])
		}
	}
}
