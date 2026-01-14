from typing import List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import JSONResponse

from ...models.request_models import ASRConfig
from ...models.response_models import ASRResponse, ErrorResponse
from ...api.dependencies import get_services
from ...utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/asr", tags=["ASR"])


@router.post("/file", response_model=ASRResponse, summary="文件语音识别")
async def recognize_file(
    file: UploadFile = File(..., description="音频文件"),
    language: str = Form("auto", description="语言设置"),
    use_itn: bool = Form(True, description="是否使用逆文本正则化"),
    vad_enabled: bool = Form(True, description="是否启用VAD"),
    emotion_detection: bool = Form(True, description="情感识别"),
    event_detection: bool = Form(True, description="事件检测"),
    services: dict = Depends(get_services)
):
    """
    上传音频文件进行语音识别

    支持的音频格式: wav, mp3, m4a, flac等
    最大文件大小: 100MB
    """
    try:
        # 验证文件类型
        allowed_types = [
            "audio/wav", "audio/wave", "audio/x-wav",
            "audio/mpeg", "audio/mp3",
            "audio/x-m4a", "audio/m4a",
            "audio/flac", "audio/x-flac"
        ]

        if file.content_type not in allowed_types:
            # 检查文件扩展名
            filename_lower = file.filename.lower()
            if not any(filename_lower.endswith(ext) for ext in ['.wav', '.mp3', '.m4a', '.flac', '.ogg']):
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的文件类型: {file.content_type}"
                )

        # 读取文件内容
        file_content = await file.read()

        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="文件为空")

        # 创建配置
        config = ASRConfig(
            language=language,
            use_itn=use_itn,
            vad_enabled=vad_enabled,
            emotion_detection=emotion_detection,
            event_detection=event_detection
        )

        # 调用文件处理器
        file_processor = services["file_processor"]
        result = await file_processor.process_file(file_content, file.filename, config)

        return ASRResponse(
            status="success",
            message="识别成功",
            data=result
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文件识别API错误: {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="识别失败",
                error_code="ASR_FAILED",
                details={"error": str(e)}
            ).model_dump(mode='json')
        )


@router.post("/files/batch", summary="批量文件语音识别")
async def recognize_batch_files(
    files: List[UploadFile] = File(..., description="音频文件列表"),
    language: str = Form("auto", description="语言设置"),
    use_itn: bool = Form(True, description="是否使用逆文本正则化"),
    vad_enabled: bool = Form(True, description="是否启用VAD"),
    services: dict = Depends(get_services)
):
    """
    批量上传音频文件进行语音识别

    支持同时上传多个文件，最多10个文件
    """
    try:
        if len(files) > 10:
            raise HTTPException(status_code=400, detail="最多支持同时上传10个文件")

        if len(files) == 0:
            raise HTTPException(status_code=400, detail="请上传至少一个文件")

        # 读取所有文件内容
        file_contents = []
        filenames = []

        for file in files:
            content = await file.read()
            if len(content) == 0:
                continue
            file_contents.append(content)
            filenames.append(file.filename)

        if not file_contents:
            raise HTTPException(status_code=400, detail="所有文件都为空")

        # 创建配置
        config = ASRConfig(
            language=language,
            use_itn=use_itn,
            vad_enabled=vad_enabled
        )

        # 批量处理
        file_processor = services["file_processor"]
        results = await file_processor.process_batch_files(file_contents, filenames, config)

        # 构建响应
        response_data = []
        for filename, result in zip(filenames, results):
            response_data.append({
                "filename": filename,
                "result": result.model_dump(mode='json')
            })

        return {
            "status": "success",
            "message": f"批量处理完成，共处理 {len(results)} 个文件",
            "data": response_data
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"批量文件识别API错误: {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="批量识别失败",
                error_code="BATCH_ASR_FAILED",
                details={"error": str(e)}
            ).model_dump(mode='json')
        )


@router.get("/info", summary="获取ASR引擎信息")
async def get_asr_info(services: dict = Depends(get_services)):
    """获取ASR引擎和模型信息"""
    try:
        asr_engine = services["asr_engine"]
        info = await asr_engine.get_model_info()

        return {
            "status": "success",
            "data": info
        }

    except Exception as e:
        logger.error(f"获取ASR信息错误: {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                status="error",
                message="获取信息失败",
                error_code="INFO_FAILED",
                details={"error": str(e)}
            ).model_dump(mode='json')
        )
