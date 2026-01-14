import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

from .config import settings, get_cors_origins, validate_config
from .api.routes.asr import router as asr_router
from .api.routes.stream import router as stream_router
from .api.routes.websocket import router as websocket_router
from .api.dependencies import initialize_services
from .models.response_models import HealthResponse, ErrorResponse
from .utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时
    logger.info("Voice Engine 正在启动...")
    start_time = time.time()

    # 验证配置
    if not validate_config():
        logger.warning("模型配置验证失败，将使用在线模型")

    # 预加载模型和服务
    try:
        await initialize_services()
        elapsed = time.time() - start_time
        logger.info(f"Voice Engine 启动完成，耗时: {elapsed:.2f}秒")
    except Exception as e:
        logger.error(f"服务初始化失败: {str(e)}", exc_info=True)
        logger.warning("将继续启动，但服务可能不可用")

    yield

    # 关闭时
    logger.info("Voice Engine 正在关闭...")
    # 这里可以添加清理逻辑


# 创建FastAPI应用
app = FastAPI(
    title="Voice Engine API",
    description="""
    Voice Engine - 多语言语音识别服务

    基于SenseVoice模型提供高精度语音识别，支持：
    - 文件语音识别
    - 实时流式识别
    - 情感识别和事件检测
    - 多语言支持 (中文、英文、粤语、日语、韩语)

    ## 主要特性
    - 🚀 高性能异步处理
    - 🎯 实时流式识别
    - 🌍 多语言支持
    - 😊 情感和事件检测
    - 📊 自动API文档生成
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,  # 自定义docs
    redoc_url=None  # 自定义redoc
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 自定义异常处理器
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            status="error",
            message=exc.detail,
            error_code=f"HTTP_{exc.status_code}"
        ).model_dump(mode='json')
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"未处理的异常: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            status="error",
            message="服务器内部错误",
            error_code="INTERNAL_ERROR",
            details={"error": str(exc)} if settings.debug else None
        ).model_dump(mode='json')
    )

# 注册路由
app.include_router(asr_router, prefix="/api/v1")
app.include_router(stream_router, prefix="/api/v1")
app.include_router(websocket_router, prefix="/api/v1")

# 健康检查端点
@app.get("/health", response_model=HealthResponse, summary="健康检查")
async def health_check():
    """检查服务健康状态"""
    from .api.dependencies import get_asr_engine

    try:
        asr_engine = await get_asr_engine()
        model_loaded = asr_engine.is_loaded

        # 获取活跃会话数
        try:
            from .api.dependencies import get_stream_processor
            stream_processor = await get_stream_processor()
            active_sessions = await stream_processor.get_active_sessions_count()
        except:
            active_sessions = 0

        return HealthResponse(
            status="healthy" if model_loaded else "unhealthy",
            version="1.0.0",
            uptime=time.time() - time.time(),  # 简化实现
            model_loaded=model_loaded,
            active_sessions=active_sessions
        )

    except Exception as e:
        logger.error(f"健康检查失败: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            version="1.0.0",
            uptime=0.0,
            model_loaded=False,
            active_sessions=0
        )

# 自定义API文档
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - API文档",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js",
        swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css",
    )

# 根路径重定向到文档
@app.get("/", include_in_schema=False)
async def root():
    """重定向到API文档"""
    return {
        "message": "Welcome to Voice Engine API",
        "docs": "/docs",
        "health": "/health",
        "version": "1.0.0"
    }

# 自定义OpenAPI配置
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )

    # 添加服务器信息
    openapi_schema["servers"] = [
        {"url": f"http://localhost:{settings.port}", "description": "本地开发服务器"},
        {"url": f"http://{settings.host}:{settings.port}", "description": "生产服务器"},
    ]

    # 添加安全方案 (如果需要)
    if hasattr(settings, 'api_token') and settings.api_token:
        openapi_schema["components"]["securitySchemes"] = {
            "bearerAuth": {
                "type": "http",
                "scheme": "bearer",
                "bearerFormat": "JWT"
            }
        }
        openapi_schema["security"] = [{"bearerAuth": []}]

    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# 启动信息
if __name__ == "__main__":
    import uvicorn

    logger.info(f"启动Voice Engine服务器 - 主机: {settings.host}, 端口: {settings.port}")

    uvicorn.run(
        "server.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
