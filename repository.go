package faceauth

import "context"

// FaceTemplateRepo は顔テンプレートの永続化を行う。
type FaceTemplateRepo interface {
	Save(ctx context.Context, tpl FaceTemplate) error
	FindByUserID(ctx context.Context, userID string) (*FaceTemplate, error)
	Delete(ctx context.Context, userID string) error
}
