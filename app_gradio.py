"""
Gradio interface for Multi-Modal AI API
Provides a web UI for image captioning and visual question answering
"""
import gradio as gr
from PIL import Image
import torch
from app.models import MultiModalModel
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize model (lazy loading)
model = None

def get_model():
    """Lazy load model"""
    global model
    if model is None:
        logger.info("Loading model...")
        model = MultiModalModel()
        logger.info("Model loaded!")
    return model


def generate_caption(image, max_length, num_beams):
    """
    Generate caption for uploaded image
    
    Args:
        image: PIL Image from Gradio
        max_length: Maximum caption length
        num_beams: Number of beams for generation
    
    Returns:
        Generated caption string
    """
    if image is None:
        return "Please upload an image first!"
    
    try:
        model_instance = get_model()
        caption = model_instance.generate_caption(
            image,
            max_length=int(max_length),
            num_beams=int(num_beams)
        )
        return caption
    except Exception as e:
        logger.error(f"Error generating caption: {str(e)}")
        return f"Error: {str(e)}"


def answer_question(image, question, max_length):
    """
    Answer question about uploaded image
    
    Args:
        image: PIL Image from Gradio
        question: Question string
        max_length: Maximum answer length
    
    Returns:
        Answer string
    """
    if image is None:
        return "Please upload an image first!"
    
    if not question or len(question.strip()) < 3:
        return "Please enter a valid question (at least 3 characters)"
    
    try:
        model_instance = get_model()
        answer = model_instance.answer_question(
            image,
            question,
            max_length=int(max_length)
        )
        return answer
    except Exception as e:
        logger.error(f"Error answering question: {str(e)}")
        return f"Error: {str(e)}"


# Create Gradio interface with tabs
with gr.Blocks(
    title="Multi-Modal AI Demo",
    theme=gr.themes.Soft()
) as demo:
    
    gr.Markdown(
        """
        # 🎨 Multi-Modal AI Demo
        
        This application uses **BLIP-2** (Salesforce), a state-of-the-art multi-modal transformer,
        to understand and describe images.
        
        **Capabilities:**
        - 📝 **Image Captioning**: Generate natural language descriptions
        - 💬 **Visual Q&A**: Answer questions about image content
        
        Built with: FastAPI, PyTorch, Transformers, Gradio | [GitHub](#) | [LinkedIn](#)
        """
    )
    
    # Tab 1: Image Captioning
    with gr.Tab("📝 Image Captioning"):
        gr.Markdown("### Upload an image to generate a caption")
        
        with gr.Row():
            with gr.Column(scale=1):
                caption_image = gr.Image(
                    type="pil",
                    label="Upload Image",
                    height=400
                )
                
                with gr.Accordion("Advanced Settings", open=False):
                    caption_max_length = gr.Slider(
                        minimum=20,
                        maximum=100,
                        value=50,
                        step=5,
                        label="Maximum Caption Length",
                        info="Longer captions may be more detailed"
                    )
                    caption_num_beams = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Number of Beams",
                        info="Higher = better quality but slower"
                    )
                
                caption_button = gr.Button("Generate Caption", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                caption_output = gr.Textbox(
                    label="Generated Caption",
                    placeholder="Caption will appear here...",
                    lines=5,
                    max_lines=10
                )
                
                # Example images
                gr.Examples(
                    examples=[
                        ["examples/sample_images/corgi_small.jpg"],
                        ["examples/sample_images/pizza_small.jpg"],
                        ["examples/sample_images/tokio_small.jpg"],
                    ],
                    inputs=caption_image,
                    label="Try these examples (if available)"
                )
        
        caption_button.click(
            fn=generate_caption,
            inputs=[caption_image, caption_max_length, caption_num_beams],
            outputs=caption_output
        )
    
    # Tab 2: Visual Question Answering
    with gr.Tab("💬 Visual Q&A"):
        gr.Markdown("### Upload an image and ask a question about it")
        
        with gr.Row():
            with gr.Column(scale=1):
                vqa_image = gr.Image(
                    type="pil",
                    label="Upload Image",
                    height=400
                )
                
                vqa_question = gr.Textbox(
                    label="Your Question",
                    placeholder="What is in this image?",
                    lines=2
                )
                
                with gr.Accordion("Advanced Settings", open=False):
                    vqa_max_length = gr.Slider(
                        minimum=10,
                        maximum=100,
                        value=50,
                        step=5,
                        label="Maximum Answer Length"
                    )
                
                vqa_button = gr.Button("Answer Question", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                vqa_output = gr.Textbox(
                    label="Answer",
                    placeholder="Answer will appear here...",
                    lines=5,
                    max_lines=10
                )
                
                # Example questions
                gr.Markdown(
                    """
                    **Example questions to try:**
                    - What color is the main object?
                    - How many people are in this image?
                    - What is the weather like?
                    - What time of day is it?
                    - Where was this photo taken?
                    """
                )
        
        vqa_button.click(
            fn=answer_question,
            inputs=[vqa_image, vqa_question, vqa_max_length],
            outputs=vqa_output
        )
    
    # Tab 3: About
    with gr.Tab("ℹ️ About"):
        gr.Markdown(
            """
            ## About This Project
            
            ### Technical Stack
            - **Model**: BLIP-2 (Salesforce) - 2.7B parameters
            - **Framework**: PyTorch, Transformers (Hugging Face)
            - **Backend**: FastAPI
            - **Frontend**: Gradio
            - **Deployment**: Docker, UV package manager
            
            ### Model Details
            BLIP-2 is a cutting-edge multi-modal transformer that bridges vision and language.
            It uses:
            - Vision encoder to understand images
            - Q-Former to align visual and text representations  
            - Language model to generate natural language
            
            ### Performance
            - First inference: ~3-5 seconds (model loading)
            - Subsequent inferences: ~1-2 seconds
            - Supports: JPEG, PNG, BMP, GIF
            - Max image size: 4096x4096 pixels
            
            ### About Me
            I'm a Machine Learning Engineer with expertise in computer vision and transformers.
            This project demonstrates:
            - Building production-ready ML APIs
            - Working with multi-modal models
            - Cloud-native development practices
            - Modern Python tooling (UV, Docker)
            
            **Background:**
            - 4 years of ML/CV experience
            - Published research on self-supervised learning for seismic data
            - Recently completed AWS Developer Associate training
            - Trilingual: Portuguese 🇧🇷 | Spanish 🇪🇸 | English 🇬🇧
            
            ---
            
            📧 Contact: [your.email@example.com](mailto:your.email@example.com)
            
            💼 LinkedIn: [Your LinkedIn](#)
            
            🐙 GitHub: [Your GitHub](#)
            """
        )

# Launch the app
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,        # Gradio default port
        share=False,             # Set to True for temporary public URL
        show_error=True          # Show detailed errors for debugging
    )