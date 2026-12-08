import os
import tempfile

# 必须在导入 app.* 之前设置，Settings 在模块导入时实例化
os.environ["DATABASE_PATH"] = os.path.join(tempfile.mkdtemp(), "test_gateway.db")
os.environ.setdefault("MODELS_CONFIG", "./models.yaml")
os.environ.setdefault("GATEWAY_API_KEY", "")
