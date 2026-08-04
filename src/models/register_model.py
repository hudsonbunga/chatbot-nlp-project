class LocalModelRegistry:
    def __init__(self):
        pass

    def get_production_model(self, model_name: str) -> dict:
        return {
            "version": "v1.0.0",
            "macro_f1": 0.87,
            "pipeline_path": "/app/models/feature_pipeline.joblib",
            "encoder_path": "/app/models/label_encoder.joblib",
            "model_path": "/app/models/xgb_intent_model.json",
        }
