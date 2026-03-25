package faceauth

import "errors"

var (
	// ErrNotAvailable はONNXモデルが未ロードで顔認証が使用不可の場合に返される。
	ErrNotAvailable = errors.New("faceauth: face authentication not available")

	// ErrInsufficientFrames はフレーム数が不足している場合に返される。
	ErrInsufficientFrames = errors.New("faceauth: insufficient frames")

	// ErrNoFaceDetected はフレーム内に顔が検出されなかった場合に返される。
	ErrNoFaceDetected = errors.New("faceauth: no face detected")

	// ErrTemplateNotRegistered は顔テンプレートが未登録の場合に返される。
	ErrTemplateNotRegistered = errors.New("faceauth: face template not registered")
)
