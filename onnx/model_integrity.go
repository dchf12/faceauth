package onnx

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

// ErrModelIntegrityMismatch はモデルファイルのSHA256が期待値と一致しない場合に返される。
var ErrModelIntegrityMismatch = errors.New("faceauth/onnx: model integrity mismatch")

const (
	defaultRetinaModelSHA256  = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
	defaultArcFaceModelSHA256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
)

// IntegrityOption はモデル整合性チェックのオプション。
type IntegrityOption func(*integrityConfig)

type integrityConfig struct {
	disableCheck    bool
	retinaSHA256    string
	arcfaceSHA256   string
}

// WithDisableCheck はSHA256チェックを無効化する。
func WithDisableCheck() IntegrityOption {
	return func(c *integrityConfig) {
		c.disableCheck = true
	}
}

// WithRetinaSHA256 はRetinaFaceモデルの期待SHA256を指定する。
func WithRetinaSHA256(hash string) IntegrityOption {
	return func(c *integrityConfig) {
		c.retinaSHA256 = hash
	}
}

// WithArcFaceSHA256 はArcFaceモデルの期待SHA256を指定する。
func WithArcFaceSHA256(hash string) IntegrityOption {
	return func(c *integrityConfig) {
		c.arcfaceSHA256 = hash
	}
}

// VerifyModelIntegrity はモデルファイルのSHA256を検証する。
func VerifyModelIntegrity(retinaPath, arcfacePath string, opts ...IntegrityOption) error {
	cfg := integrityConfig{
		retinaSHA256:  defaultRetinaModelSHA256,
		arcfaceSHA256: defaultArcFaceModelSHA256,
	}
	for _, opt := range opts {
		opt(&cfg)
	}

	if cfg.disableCheck {
		return nil
	}

	if err := verifyFileSHA256(retinaPath, cfg.retinaSHA256); err != nil {
		return fmt.Errorf("retinaface: %w", err)
	}
	if err := verifyFileSHA256(arcfacePath, cfg.arcfaceSHA256); err != nil {
		return fmt.Errorf("arcface: %w", err)
	}
	return nil
}

func verifyFileSHA256(path, expectedHex string) error {
	if expectedHex == "" {
		return fmt.Errorf("%w: expected checksum is empty", ErrModelIntegrityMismatch)
	}
	sum, err := fileSHA256(path)
	if err != nil {
		return err
	}

	got := strings.ToLower(sum)
	want := strings.ToLower(strings.TrimSpace(expectedHex))
	if got != want {
		return fmt.Errorf("%w: path=%s expected=%s actual=%s", ErrModelIntegrityMismatch, path, want, got)
	}
	return nil
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
