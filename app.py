import gradio as gr
from src.predict import predict_emotion
import pandas as pd

emoji_map = {
    "sadness": "😢",
    "joy": "😊",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲"
}

def analyze(text):
    if not text.strip():
        return "Please enter some text to analyze.", None, ""

    result = predict_emotion(text)
    emotion = result["emotion"]
    emoji = emoji_map[emotion]
    confidence = result["confidence"]
    intensity = result["intensity"]

    scores_df = pd.DataFrame(
        result["scores"].items(),
        columns=["Emotion", "Confidence"]
    )
    
    analysis_html = f"""
    <div style="padding: 20px; border-radius: 12px; background-color: {result['color'] + '22'}; border-left: 6px solid {result['color']};">
        <h2 style="margin-top: 0; color: {result['color']};">{emotion.capitalize()} {emoji}</h2>
        <p><strong>Status:</strong> {result['context']}</p>
        <p><strong>Intensity:</strong> {intensity} ({confidence:.1%})</p>
        <hr style="border: 0; border-top: 1px solid #ddd; margin: 10px 0;">
        <p style="font-style: italic; color: #555;">"{result['advice']}"</p>
    </div>
    """

    return analysis_html, scores_df

# Sample inputs for the user
examples = [
    ["I feel so overwhelmed with work and I can't focus."],
    ["I just received a beautiful flower and it made my day!"],
    ["I'm worried about the upcoming exam, what if I fail?"],
    ["Someone cut me off in traffic and I'm really frustrated."]
]

with gr.Blocks(theme=gr.themes.Soft(), css=".container { max-width: 900px; margin: auto; }") as demo:
    gr.Markdown(
        """
        # 🧠 Mental Health Emotion Detector
        ### Fine-tuned DistilBERT for Emotional Insight
        *Type how you're feeling today to get an emotional analysis and supportive feedback.*
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                lines=5,
                placeholder="Share your thoughts...",
                label="Your Expression"
            )
            submit_btn = gr.Button("Analyze Emotion", variant="primary")
            gr.Examples(examples, inputs=input_text)
            
        with gr.Column(scale=1):
            output_html = gr.HTML(label="Analysis Result")
            output_plot = gr.BarPlot(
                x="Emotion",
                y="Confidence",
                title="Emotion Confidence Scores"
            )

    submit_btn.click(
        fn=analyze,
        inputs=input_text,
        outputs=[output_html, output_plot]
    )

    gr.Markdown(
        """
        ---
        **Privacy Note:** Your input is processed locally for this session and is not stored. 
        *If you are in a crisis, please seek professional help or contact a local helpline.*
        """
    )

if __name__ == "__main__":
    demo.launch()