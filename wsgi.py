"""
WSGI entry point for Clara AI Backend
Used for production deployment with Gunicorn or Uvicorn
"""

from app import app

if __name__ == "__main__":
    # This is just for direct execution (should use gunicorn instead)
    import os
    port = int(os.getenv('FLASK_PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)