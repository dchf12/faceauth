package faceauth

import (
	"context"
	"time"
)

// LivenessReason はライブネス判定結果の理由。
type LivenessReason string

const (
	LivenessReasonOK                LivenessReason = "liveness_ok"
	LivenessReasonFail              LivenessReason = "liveness_fail"
	LivenessReasonInsufficientFrames LivenessReason = "insufficient_frames"
)

// LivenessFrame はライブネス判定用の1フレーム情報。
type LivenessFrame struct {
	Image     []byte        // JPEG bytes
	Embedding FaceEmbedding
	Timestamp time.Time
}

// LivenessResult はライブネス判定結果。
type LivenessResult struct {
	IsLive     bool
	Confidence float32
	Reason     LivenessReason
}

// LivenessChecker は複数フレームからライブネスを判定する。
type LivenessChecker interface {
	Check(ctx context.Context, frames []LivenessFrame) (LivenessResult, error)
}
