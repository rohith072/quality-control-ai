import anthropic
import base64
import json
from pathlib import Path

client = anthropic.Anthropic()

def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")

def analyze_with_agent(image_path, detections, video_metrics=None):
    """Use Claude AI to generate full quality control report"""

    detection_summary = json.dumps(detections, indent=2)
    video_summary = json.dumps(video_metrics, indent=2) if video_metrics else "N/A"

    # Encode image for vision
    img_data = encode_image(image_path)

    prompt = f"""You are an expert Quality Control AI Agent for a manufacturing facility.

Analyze the following detection data and generate a comprehensive quality control report.

DETECTION DATA:
{detection_summary}

VIDEO METRICS:
{video_summary}

Please provide:
1. **Executive Summary** - Overall quality assessment
2. **Piece Analysis** - Detailed analysis of each detected piece
3. **Dimension Report** - Size consistency analysis
4. **Production Speed** - Pieces per minute assessment (if video data available)
5. **Algorithm Used** - What detection algorithm was applied and why
6. **Quality Score** - Overall score out of 100
7. **Recommendations** - Actionable improvements
8. **Anomalies Detected** - Any irregular pieces or outliers

Be specific, professional, and data-driven."""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": img_data
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    )

    return response.content[0].text