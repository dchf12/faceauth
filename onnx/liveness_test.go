package onnx_test

import (
	"context"
	"testing"
	"time"

	"github.com/dchf12/faceauth"
	"github.com/dchf12/faceauth/onnx"
)

func makeEmbedding(base float32, jitter float32) faceauth.FaceEmbedding {
	emb := make(faceauth.FaceEmbedding, faceauth.EmbeddingDim)
	for i := range emb {
		emb[i] = base + jitter*float32(i%7)/7.0
	}
	return emb
}

func makeFrames(count int, baseEmb float32, jitter float32) []faceauth.LivenessFrame {
	frames := make([]faceauth.LivenessFrame, count)
	for i := range frames {
		frames[i] = faceauth.LivenessFrame{
			Image:     []byte("fake-jpeg"),
			Embedding: makeEmbedding(baseEmb, jitter+float32(i)*0.001),
			Timestamp: time.Now().Add(time.Duration(i) * 500 * time.Millisecond),
		}
	}
	return frames
}

func TestLivenessChecker_LivePerson(t *testing.T) {
	t.Parallel()
	checker := onnx.NewLivenessChecker()
	ctx := context.Background()

	frames := makeFrames(5, 0.1, 0.02)
	result, err := checker.Check(ctx, frames)
	if err != nil {
		t.Fatalf("Check failed: %v", err)
	}
	if !result.IsLive {
		t.Errorf("expected live person, got reason=%s, confidence=%.3f", result.Reason, result.Confidence)
	}
}

func TestLivenessChecker_StaticPhoto(t *testing.T) {
	t.Parallel()
	checker := onnx.NewLivenessChecker()
	ctx := context.Background()

	emb := makeEmbedding(0.5, 0.0)
	frames := make([]faceauth.LivenessFrame, 5)
	for i := range frames {
		frames[i] = faceauth.LivenessFrame{
			Image:     []byte("photo-jpeg"),
			Embedding: emb,
			Timestamp: time.Now().Add(time.Duration(i) * 500 * time.Millisecond),
		}
	}

	result, err := checker.Check(ctx, frames)
	if err != nil {
		t.Fatalf("Check failed: %v", err)
	}
	if result.IsLive {
		t.Error("expected static photo rejection")
	}
	if result.Reason != faceauth.LivenessReasonFail {
		t.Errorf("reason = %q, want %q", result.Reason, faceauth.LivenessReasonFail)
	}
}

func TestLivenessChecker_InsufficientFrames(t *testing.T) {
	t.Parallel()
	checker := onnx.NewLivenessChecker()
	ctx := context.Background()

	frames := makeFrames(2, 0.1, 0.01)
	result, err := checker.Check(ctx, frames)
	if err != nil {
		t.Fatalf("Check failed: %v", err)
	}
	if result.IsLive {
		t.Error("expected failure with insufficient frames")
	}
	if result.Reason != faceauth.LivenessReasonInsufficientFrames {
		t.Errorf("reason = %q, want %q", result.Reason, faceauth.LivenessReasonInsufficientFrames)
	}
}

func TestLivenessChecker_EmptyFrames(t *testing.T) {
	t.Parallel()
	checker := onnx.NewLivenessChecker()
	ctx := context.Background()

	result, err := checker.Check(ctx, nil)
	if err != nil {
		t.Fatalf("Check failed: %v", err)
	}
	if result.IsLive {
		t.Error("expected failure with empty frames")
	}
}
