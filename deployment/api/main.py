import logging
import time
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import issparse
import xgboost as xgb

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

# Ensure workspace root is in sys.path
import sys
sys.path.append("/workspace")

from src.features.preprocess import TextCleaner
from src.features.build_features import TextMetadataExtractor
from src.models.register_model import LocalModelRegistry
from deployment.api.schemas import (
    PredictionRequest, 
    PredictionResponse, 
    BatchPredictionRequest, 
    BatchPredictionResponse, 
    HealthResponse
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle memory-efficient ML model loading.
    Loads and caches the Production model assets strictly once during API startup,
    releasing references upon server termination.
    """
    logger.info("Initializing API Lifespan boot sequence...")
    try:
        # Step 1: Connect to Model Registry database
        registry = LocalModelRegistry()
        logger.info("Connected to local Model Registry database successfully.")
        
        # Step 2: Fetch the active Production model
        prod_meta = registry.get_production_model("Customer_Support_Intent_Classifier")
        if not prod_meta:
            logger.error("API failed to boot: No model found in 'Production' stage inside the registry!")
            raise RuntimeError("Boot sequence aborted: Active production model is missing.")
            
        logger.info(f"Retrieved Production model version: {prod_meta['version']}")
        logger.info(f"Model Macro F1 Score: {prod_meta['macro_f1']:.4%}")
        
        # Step 3: Load serialized binaries into memory (Singletons)
        feature_pipeline = joblib.load(prod_meta["pipeline_path"])
        label_encoder = joblib.load(prod_meta["encoder_path"])
        
        # Load native XGBoost model
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(prod_meta["model_path"])
        
        # Cache singletons in application state
        app.state.pipeline = feature_pipeline
        app.state.label_encoder = label_encoder
        app.state.model = xgb_model
        app.state.model_version = prod_meta["version"]
        app.state.loaded_at = datetime.utcnow().isoformat()
        
        logger.info(f"Model assets for version {prod_meta['version']} successfully loaded into memory cache.")
        yield
        
    except Exception as e:
        logger.critical(f"Unhandled exception during server boot lifecycle: {str(e)}", exc_info=True)
        raise e
    finally:
        logger.info("API Lifespan teardown initiated. Releasing memory caches...")
        if hasattr(app.state, "pipeline"):
            del app.state.pipeline
        if hasattr(app.state, "label_encoder"):
            del app.state.label_encoder
        if hasattr(app.state, "model"):
            del app.state.model
        logger.info("Teardown completed. Server shutdown finalized.")


# Initialize FastAPI with metadata
app = FastAPI(
    title="Customer Support Chatbot NLP API",
    description=(
        "Production-grade, security-hardened REST API for intent classification and fallback routing.\n"
        "Integrates high-dimensional hybrid features, optimized class-weighted XGBoost, and strict SLA compliance."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/health", 
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["Monitoring"],
    summary="Validate system and model operational states."
)
async def health_check():
    """
    Performs real-time diagnostics on API memory buffers, checking if the
    serialized feature transformation and tree prediction pipelines are loaded.
    """
    model_loaded = (
        hasattr(app.state, "pipeline") and 
        hasattr(app.state, "label_encoder") and 
        hasattr(app.state, "model")
    )
    
    if not model_loaded:
        logger.error("Health check failed: Cached ML models are missing from RAM buffers!")
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            model_version="none"
        )
        
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=app.state.model_version
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference"],
    summary="Classify a single raw text customer support query."
)
async def predict_intent(request: PredictionRequest):
    """
    Loads, cleans, and classifies an incoming support ticket raw text payload, returning 
    the predicted intent classification label and probability scores.
    
    Implements a strict business logic threshold (60% SLA constraint):
    If maximum prediction confidence falls below 60%, the API automatically redirects
    the response to the 'human_agent' intent to shield user satisfaction from guessing.
    """
    start_time = time.time()
    
    try:
        # Access memory singletons
        pipeline = app.state.pipeline
        label_encoder = app.state.label_encoder
        model = app.state.model
        model_version = app.state.model_version
    except AttributeError:
        logger.error("Inference route triggered but ML singletons are not loaded in memory.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is currently unavailable or undergoing hot-swapping."
        )

    try:
        # Wrap input into DataFrame format expected by sklearn pipelines
        df_input = pd.DataFrame([{"text": request.text}])
        
        # Transform inputs (Text Cleaning + Sparse/Dense Feature Union)
        X_features = pipeline.transform(df_input)
        
        # Coerce to CSR Sparse Matrix if needed and cast to float32 for XGBoost compatibility
        if issparse(X_features):
            X_features = X_features.tocsr().astype(np.float32)
            
        # Run inference probabilities
        probs = model.predict_proba(X_features)[0]
        max_idx = np.argmax(probs)
        confidence = float(probs[max_idx])
        predicted_intent = str(label_encoder.classes_[max_idx])
        
        # Enforce business fallback safety rules
        original_intent = predicted_intent
        is_fallback_triggered = False
        
        # Operating Fallback Confidence Threshold (60%)
        if confidence < 0.60:
            predicted_intent = "human_agent"
            is_fallback_triggered = True
            logger.info(
                f"SLA Safeguard Triggered! Predicted '{original_intent}' with low confidence ({confidence:.2%}). "
                f"Routed query asynchronously to fallback 'human_agent'."
            )
            
        latency = (time.time() - start_time) * 1000
        logger.info(
            f"Prediction completed: '{request.text[:40]}...' -> Intent: '{predicted_intent}' "
            f"(Original: '{original_intent}', Conf: {confidence:.2%}, Fallback: {is_fallback_triggered}) | Latency: {latency:.2f}ms"
        )
        
        return PredictionResponse(
            intent=predicted_intent,
            confidence=confidence,
            timestamp=datetime.utcnow().isoformat() + "Z",
            model_version=model_version
        )
        
    except Exception as e:
        logger.error(f"Prediction route processing failure: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal inference failure: {str(e)}"
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference"],
    summary="Process multiple customer support queries in a single high-throughput batch."
)
async def predict_intent_batch(request: BatchPredictionRequest):
    """
    Transforms and predicts an array of raw client text queries concurrently in a highly 
    efficient vectorized batch, matching response indices with input lists.
    
    Enforces identical 60% confidence fallbacks on each sub-prediction.
    """
    start_time = time.time()
    
    try:
        pipeline = app.state.pipeline
        label_encoder = app.state.label_encoder
        model = app.state.model
        model_version = app.state.model_version
    except AttributeError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is currently unavailable or undergoing hot-swapping."
        )

    try:
        # Load queries into unified Pandas Series to process vector operations cleanly
        texts = [q.text for q in request.queries]
        df_batch = pd.DataFrame({"text": texts})
        
        # Pipeline transformations
        X_features = pipeline.transform(df_batch)
        if issparse(X_features):
            X_features = X_features.tocsr().astype(np.float32)
            
        # Predict entire batch probabilities in a single forward pass
        probs_matrix = model.predict_proba(X_features)
        
        responses = []
        for i, probs in enumerate(probs_matrix):
            max_idx = np.argmax(probs)
            confidence = float(probs[max_idx])
            predicted_intent = str(label_encoder.classes_[max_idx])
            
            # Enforce 60% confidence checks
            if confidence < 0.60:
                predicted_intent = "human_agent"
                
            responses.append(
                PredictionResponse(
                    intent=predicted_intent,
                    confidence=confidence,
                    timestamp=datetime.utcnow().isoformat() + "Z",
                    model_version=model_version
                )
            )
            
        latency = (time.time() - start_time) * 1000
        logger.info(
            f"Batch inference completed. Queries processed: {len(texts)} | Total Latency: {latency:.2f}ms"
        )
        
        return BatchPredictionResponse(predictions=responses)
        
    except Exception as e:
        logger.error(f"Batch prediction processing failure: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference failure: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    # Boot default uvicorn server locally for development testing
    uvicorn.run("deployment.api.main:app", host="0.0.0.0", port=8000, reload=True)
