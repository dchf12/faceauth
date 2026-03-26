package onnx_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/dchf12/faceauth/onnx"
)

func TestVerifyModelIntegrity_Success(t *testing.T) {
	tmp := t.TempDir()
	retina := filepath.Join(tmp, "retinaface.onnx")
	arcface := filepath.Join(tmp, "arcface.onnx")

	if err := os.WriteFile(retina, []byte("retina"), 0600); err != nil {
		t.Fatalf("write retina: %v", err)
	}
	if err := os.WriteFile(arcface, []byte("arcface"), 0600); err != nil {
		t.Fatalf("write arcface: %v", err)
	}

	// SHA256 of "retina" and "arcface" (printf without newline)
	err := onnx.VerifyModelIntegrity(retina, arcface,
		onnx.WithRetinaSHA256("a44a673a8c66e9d7f6f93e7bee771d879c65566b721e648f83cda85de9aaadaa"),
		onnx.WithArcFaceSHA256("3cff31ba45a8b5b38307d6110ba51d0a8de56b1e07a3e71bcaedebb2c0832536"),
	)
	if err != nil {
		t.Fatalf("VerifyModelIntegrity failed: %v", err)
	}
}

func TestVerifyModelIntegrity_Mismatch(t *testing.T) {
	tmp := t.TempDir()
	retina := filepath.Join(tmp, "retinaface.onnx")
	arcface := filepath.Join(tmp, "arcface.onnx")

	if err := os.WriteFile(retina, []byte("retina"), 0600); err != nil {
		t.Fatalf("write retina: %v", err)
	}
	if err := os.WriteFile(arcface, []byte("arcface"), 0600); err != nil {
		t.Fatalf("write arcface: %v", err)
	}

	err := onnx.VerifyModelIntegrity(retina, arcface,
		onnx.WithRetinaSHA256("deadbeef"),
		onnx.WithArcFaceSHA256("deadbeef"),
	)
	if !errors.Is(err, onnx.ErrModelIntegrityMismatch) {
		t.Fatalf("expected ErrModelIntegrityMismatch, got %v", err)
	}
}

func TestVerifyModelIntegrity_Disabled(t *testing.T) {
	err := onnx.VerifyModelIntegrity("nonexistent", "nonexistent", onnx.WithDisableCheck())
	if err != nil {
		t.Fatalf("expected nil when disabled, got %v", err)
	}
}
