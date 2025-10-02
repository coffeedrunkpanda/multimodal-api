"""
Model loading and inference logic
Handles BLIP-2 model initialization and generation
"""
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class MultiModalModel:
    """
    Wrapper for BLIP-2 multi-modal model
    Handles image captioning and visual question answering
    """
    
    def __init__(self, model_name: str = "Salesforce/blip2-opt-2.7b"):
        """
        Initialize the model and processor
        
        Args:
            model_name: HuggingFace model identifier
        """
        self.model_name = model_name
        self.device = self._get_device()
        
        logger.info(f"Loading model: {model_name}")
        logger.info(f"Using device: {self.device}")
        
        try:
            # Load processor and model
            self.processor = Blip2Processor.from_pretrained(model_name)
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            # Move model to device if not using device_map
            if self.device != "cuda":
                self.model = self.model.to(self.device)
            
            self.model.eval()  # Set to evaluation mode
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def _get_device(self) -> str:
        """Determine the best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            # Apple Silicon GPU
            return "mps"
        else:
            return "cpu"
    
    def generate_caption(
        self,
        image: Image.Image,
        max_length: int = 50,
        num_beams: int = 5
    ) -> str:
        """
        Generate a caption for an image
        
        Args:
            image: PIL Image object
            max_length: Maximum length of generated caption
            num_beams: Number of beams for beam search
        
        Returns:
            Generated caption as string
        """
        try:
            # Process image
            inputs = self.processor(image, return_tensors="pt").to(
                self.device,
                dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Generate caption
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True
                )
            
            # Decode caption
            caption = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0].strip()
            
            return caption
            
        except Exception as e:
            logger.error(f"Error generating caption: {str(e)}")
            raise
    
    def answer_question(
        self,
        image: Image.Image,
        question: str,
        max_length: int = 50
    ) -> str:
        """
        Answer a question about an image
        
        Args:
            image: PIL Image object
            question: Question to answer
            max_length: Maximum length of answer
        
        Returns:
            Answer as string
        """
        try:
            # Process image and question
            inputs = self.processor(
                image,
                question,
                return_tensors="pt"
            ).to(
                self.device,
                dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Generate answer
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=5,
                    early_stopping=True
                )
            
            # Decode answer
            answer = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0].strip()
            
            return answer
            
        except Exception as e:
            logger.error(f"Error answering question: {str(e)}")
            raise
    
    def unload(self):
        """Unload model from memory"""
        try:
            del self.model
            del self.processor
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("Model unloaded successfully")
        except Exception as e:
            logger.error(f"Error unloading model: {str(e)}")