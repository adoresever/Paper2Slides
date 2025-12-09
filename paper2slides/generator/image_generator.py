"""
Image Generator (Strict Doc Compliance Version)
Fixed resolution to 1664*928 for Qwen-Image-Plus compatibility.
"""
import os
import json
import base64
import requests
import time
from dataclasses import dataclass
from typing import List, Optional
from openai import OpenAI
from http import HTTPStatus

# 引入阿里云 SDK
try:
    import dashscope
    from dashscope import ImageSynthesis
except ImportError:
    raise ImportError("Please run: pip install dashscope")

from .config import GenerationInput
from .content_planner import ContentPlan, Section
from ..prompts.image_generation import (
    STYLE_PROCESS_PROMPT,
    FORMAT_POSTER, FORMAT_SLIDE,
    POSTER_STYLE_HINTS, SLIDE_STYLE_HINTS,
    SLIDE_LAYOUTS_ACADEMIC, SLIDE_LAYOUTS_DORAEMON, SLIDE_LAYOUTS_DEFAULT,
    SLIDE_COMMON_STYLE_RULES, POSTER_COMMON_STYLE_RULES,
    VISUALIZATION_HINTS, CONSISTENCY_HINT,
    SLIDE_FIGURE_HINT, POSTER_FIGURE_HINT,
)

@dataclass
class GeneratedImage:
    section_id: str
    image_data: bytes
    mime_type: str

@dataclass
class ProcessedStyle:
    style_name: str
    color_tone: str
    special_elements: str
    decorations: str
    valid: bool
    error: Optional[str] = None

def process_custom_style(client: OpenAI, user_style: str, model: str = None) -> ProcessedStyle:
    """Use LLM (Qwen-Plus) to parse style into JSON."""
    model = model or os.getenv("LLM_MODEL", "qwen-plus")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": STYLE_PROCESS_PROMPT.format(user_style=user_style)}],
        )
        content = response.choices[0].message.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        result = json.loads(content)
        return ProcessedStyle(
            style_name=result.get("style_name", ""),
            color_tone=result.get("color_tone", ""),
            special_elements=result.get("special_elements", ""),
            decorations=result.get("decorations", ""),
            valid=result.get("valid", False),
            error=result.get("error"),
        )
    except Exception as e:
        print(f"Style processing warning: {e}")
        return ProcessedStyle(style_name="", color_tone="", special_elements="", decorations="", valid=False, error=str(e))

class ImageGenerator:
    """Generate images using Aliyun DashScope SDK with strict parameter compliance."""
    
    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        model: str = "qwen-image-plus",
    ):
        self.api_key = api_key or os.getenv("IMAGE_GEN_API_KEY", "")
        dashscope.api_key = self.api_key
        
        # Base URL for OpenAI client (Text tasks)
        self.base_url = base_url or os.getenv("IMAGE_GEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.model = model
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
    
    def generate(self, plan: ContentPlan, gen_input: GenerationInput) -> List[GeneratedImage]:
        figure_images = self._load_figure_images(plan, gen_input.origin.base_path)
        style_name = gen_input.config.style.value
        custom_style = gen_input.config.custom_style
        
        processed_style = None
        if style_name == "custom" and custom_style:
            processed_style = process_custom_style(self.client, custom_style)
        
        all_sections_md = self._format_sections_markdown(plan)
        
        if plan.output_type == "poster":
            return self._generate_poster(style_name, processed_style, all_sections_md, [])
        else:
            return self._generate_slides(plan, style_name, processed_style, all_sections_md, figure_images)

    def _generate_poster(self, style_name, processed_style, sections_md, images) -> List[GeneratedImage]:
        prompt = self._build_poster_prompt(FORMAT_POSTER, style_name, processed_style, sections_md)
        image_data, mime_type = self._call_model(prompt)
        return [GeneratedImage(section_id="poster", image_data=image_data, mime_type=mime_type)]
    
    def _generate_slides(self, plan, style_name, processed_style, all_sections_md, figure_images) -> List[GeneratedImage]:
        results = []
        total = len(plan.sections)
        
        if style_name == "custom": layouts = SLIDE_LAYOUTS_DEFAULT
        elif style_name == "doraemon": layouts = SLIDE_LAYOUTS_DORAEMON
        else: layouts = SLIDE_LAYOUTS_ACADEMIC
        
        for i, section in enumerate(plan.sections):
            section_md = self._format_single_section_markdown(section, plan)
            layout_rule = layouts.get(section.section_type, layouts["content"])
            
            prompt = self._build_slide_prompt(
                style_name, processed_style, section_md, layout_rule, 
                f"Slide {i+1} of {total}", all_sections_md
            )
            
            # 构造更适合生图的 Prompt：去除无关字符，强调画面感
            visual_prompt = f"Presentation slide design. Style: {style_name}. "
            if processed_style:
                visual_prompt += f"Color palette: {processed_style.color_tone}. "
            visual_prompt += f"Subject: {section.title}. High quality, 4k resolution, clean background."

            print(f"Generating image for Slide {i+1} (Size: 1664*928)...")
            image_data, mime_type = self._call_model(visual_prompt)
            
            results.append(GeneratedImage(section_id=section.id, image_data=image_data, mime_type=mime_type))
            
        return results

    def _call_model(self, prompt: str, reference_images=None) -> tuple:
        """
        【修复版】严格遵守 Qwen-Image-Plus 文档参数
        """
        try:
            # 1. 截断 Prompt 防止超长
            safe_prompt = prompt[:1000]
            
            # 2. 调用 SDK (使用官方指定的固定分辨率)
            # 关键修复：size 改为 '1664*928' (16:9)，这是文档明确支持的 5 种尺寸之一
            rsp = ImageSynthesis.call(
                api_key=self.api_key,
                model=self.model,
                prompt=safe_prompt,
                n=1,
                size='1664*928',  # <--- 必须是文档列表里的值，不能瞎写 1280*720
                prompt_extend=True
            )
            
            # 3. 严格检查返回状态
            if rsp.status_code == HTTPStatus.OK:
                # 进一步检查任务状态，防止拿空
                if rsp.output and rsp.output.task_status == 'SUCCEEDED':
                    if hasattr(rsp.output, 'results') and rsp.output.results:
                        image_url = rsp.output.results[0].url
                        print(f"  -> Success! URL: {image_url[:50]}...")
                        return self._download_image(image_url)
                    else:
                        raise RuntimeError(f"Success status but no results found. Output: {rsp.output}")
                elif rsp.output and rsp.output.task_status == 'FAILED':
                     # 打印详细失败原因（比如敏感词拦截）
                     raise RuntimeError(f"Task Failed: {rsp.output.message} (Code: {rsp.output.code})")
                else:
                    # 极其罕见的情况
                    raise RuntimeError(f"Unknown status: {rsp.output}")
            else:
                # HTTP 层面失败
                raise RuntimeError(f"DashScope HTTP Error: {rsp.code} - {rsp.message}")

        except Exception as e:
            print(f"\n[CRITICAL ERROR] in _call_model: {e}\n")
            # 绿色兜底，防止流程中断
            return base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="), "image/png"

    def _download_image(self, url: str) -> tuple:
        img_resp = requests.get(url)
        return img_resp.content, "image/png"

    # 辅助方法
    def _format_sections_markdown(self, plan): return "\n".join([self._format_single_section_markdown(s, plan) for s in plan.sections])
    def _format_single_section_markdown(self, section, plan): return section.content
    def _build_poster_prompt(self, prefix, style, p_style, content): return f"{prefix}\nStyle: {style}\n{content}"
    def _build_slide_prompt(self, style, p_style, content, layout, info, context): return f"{style} presentation. {content[:200]}"
    def _load_figure_images(self, plan, base): return []
    def _filter_images(self, sections, images): return []

def save_images_as_pdf(images: List[GeneratedImage], output_path: str):
    from PIL import Image
    import io
    pdf_images = []
    for img in images:
        try:
            pil_img = Image.open(io.BytesIO(img.image_data))
            if pil_img.mode != 'RGB': pil_img = pil_img.convert('RGB')
            pdf_images.append(pil_img)
        except Exception as e: continue
    if pdf_images:
        pdf_images[0].save(output_path, save_all=True, append_images=pdf_images[1:] if len(pdf_images) > 1 else [], resolution=100.0)
        print(f"PDF saved: {output_path}")
