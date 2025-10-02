"""
Multi-Modal AI API
FastAPI application for image captioning and visual question answering
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import io
from PIL import Image
import logging

from app.models import MultiModalModel
from app.schema import CaptionResponse, VQAResponse, HealthResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Multi-Modal AI API",
    description="Image captioning and visual question answering using BLIP-2",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model (lazy loading)
model = None

def get_model():
    """Lazy load model to avoid loading during container build"""
    global model
    if model is None:
        logger.info("Loading multi-modal model...")
        model = MultiModalModel()
        logger.info("Model loaded successfully")
    return model


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting Multi-Modal API...")
    get_model()
    logger.info("API ready to accept requests")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with API information"""
    return HealthResponse(
        status="healthy",
        message="Multi-Modal AI API is running",
        version="1.0.0",
        endpoints={
            "/caption": "Generate image captions",
            "/vqa": "Visual question answering",
            "/health": "Health check"
        }
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model_instance = get_model()
        return HealthResponse(
            status="healthy",
            message="All systems operational",
            model_loaded=model_instance is not None
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            message=f"Error: {str(e)}",
            model_loaded=False
        )


@app.post("/caption", response_model=CaptionResponse)
async def generate_caption(
    file: UploadFile = File(..., description="Image file (JPEG, PNG)"),
    max_length: Optional[int] = Form(50, description="Maximum caption length"),
    num_beams: Optional[int] = Form(5, description="Number of beams for beam search")
):
    """
    Generate a caption for an uploaded image
    
    Args:
        file: Image file to caption
        max_length: Maximum length of generated caption
        num_beams: Number of beams for beam search (higher = better quality, slower)
    
    Returns:
        Generated caption with metadata
    """
    try:
        # Validate file type
        if not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="File must be an image (JPEG, PNG, etc.)"
            )
        
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Validate image size (prevent huge images)
        if image.size[0] * image.size[1] > 4096 * 4096:
            raise HTTPException(
                status_code=400,
                detail="Image too large. Maximum 4096x4096 pixels"
            )
        
        # Generate caption
        model_instance = get_model()
        caption = model_instance.generate_caption(
            image,
            max_length=max_length,
            num_beams=num_beams
        )
        
        logger.info(f"Generated caption for image: {file.filename}")
        
        return CaptionResponse(
            caption=caption,
            filename=file.filename,
            image_size=image.size,
            max_length=max_length,
            num_beams=num_beams
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating caption: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@app.post("/vqa", response_model=VQAResponse)
async def visual_question_answering(
    file: UploadFile = File(..., description="Image file (JPEG, PNG)"),
    question: str = Form(..., description="Question about the image"),
    max_length: Optional[int] = Form(50, description="Maximum answer length")
):
    """
    Answer a question about an uploaded image
    
    Args:
        file: Image file
        question: Question to answer about the image
        max_length: Maximum length of generated answer
    
    Returns:
        Answer to the question with metadata
    """
    try:
        # Validate file type
        if not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="File must be an image (JPEG, PNG, etc.)"
            )
        
        # Validate question
        if not question or len(question.strip()) < 3:
            raise HTTPException(
                status_code=400,
                detail="Question must be at least 3 characters"
            )
        
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Validate image size
        if image.size[0] * image.size[1] > 4096 * 4096:
            raise HTTPException(
                status_code=400,
                detail="Image too large. Maximum 4096x4096 pixels"
            )
        
        # Answer question
        model_instance = get_model()
        answer = model_instance.answer_question(
            image,
            question,
            max_length=max_length
        )
        
        logger.info(f"Answered question for image: {file.filename}")
        
        return VQAResponse(
            question=question,
            answer=answer,
            filename=file.filename,
            image_size=image.size,
            max_length=max_length
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error answering question: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    try:
        model_instance = get_model()
        return {
            "model_name": model_instance.model_name,
            "model_type": "Multi-modal transformer (BLIP-2)",
            "capabilities": ["image_captioning", "visual_question_answering"],
            "input_formats": ["JPEG", "PNG", "BMP", "GIF"],
            "max_image_size": "4096x4096 pixels"
        }
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)