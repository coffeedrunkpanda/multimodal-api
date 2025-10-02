"""
Pydantic models for request/response validation
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, Tuple


class CaptionResponse(BaseModel):
    """Response model for image captioning"""
    caption: str = Field(..., description="Generated caption")
    filename: str = Field(..., description="Original filename")
    image_size: Tuple[int, int] = Field(..., description="Image dimensions (width, height)")
    max_length: int = Field(..., description="Maximum caption length used")
    num_beams: int = Field(..., description="Number of beams used for generation")
    
    class Config:
        json_schema_extra = {
            "example": {
                "caption": "a dog sitting on a bench in a park",
                "filename": "dog.jpg",
                "image_size": [800, 600],
                "max_length": 50,
                "num_beams": 5
            }
        }


class VQAResponse(BaseModel):
    """Response model for visual question answering"""
    question: str = Field(..., description="Question asked")
    answer: str = Field(..., description="Generated answer")
    filename: str = Field(..., description="Original filename")
    image_size: Tuple[int, int] = Field(..., description="Image dimensions (width, height)")
    max_length: int = Field(..., description="Maximum answer length used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What color is the dog?",
                "answer": "brown",
                "filename": "dog.jpg",
                "image_size": [800, 600],
                "max_length": 50
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str = Field(..., description="Health status")
    message: str = Field(..., description="Status message")
    version: Optional[str] = Field(None, description="API version")
    model_loaded: Optional[bool] = Field(None, description="Whether model is loaded")
    endpoints: Optional[Dict[str, str]] = Field(None, description="Available endpoints")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "message": "All systems operational",
                "version": "1.0.0",
                "model_loaded": True
            }
        }


class ErrorResponse(BaseModel):
    """Response model for errors"""
    detail: str = Field(..., description="Error message")
    status_code: int = Field(..., description="HTTP status code")
    
    class Config:
        json_schema_extra = {
            "example": {
                "detail": "File must be an image",
                "status_code": 400
            }
        }