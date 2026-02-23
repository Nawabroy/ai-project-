
import os
import sys
import threading
import socket
import logging
import webview
from time import sleep
from flask import send_from_directory, Response

# Ensure we're in the correct directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    from app import app
except ImportError:
    print("Error: Could not import app from backend. Make sure you are in the correct directory.")
    sys.exit(1)

# Configuration for static files
FRONTEND_DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend', 'dist')

# Serve static files
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve(path):
    if path != "" and os.path.exists(os.path.join(FRONTEND_DIST, path)):
        return send_from_directory(FRONTEND_DIST, path)
    else:
        # Return index.html for SPA routing (fallback)
        # But only if it's not a file request that wasn't found
        if '.' not in path: 
            return send_from_directory(FRONTEND_DIST, 'index.html')
        else:
            return "File not found", 404

def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0

def start_server():
    # Only start if not already running (though for custom routes we generally need to be the one starting it)
    if is_port_in_use(5000):
        print("Port 5000 is already in use. Assuming server is running...")
        # Note: If an old server is running without the static routes, this will fail to load the UI.
        # Ideally, we should kill the old server.
    else:
        print("Starting Flask server for Desktop App...")
        # Disable reloader to avoid main thread issues
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

if __name__ == '__main__':
    print(f"Initialize Desktop App...")
    print(f"Frontend Dist: {FRONTEND_DIST}")
    
    if not os.path.exists(FRONTEND_DIST):
        print("Error: Frontend dist directory not found. Please run 'npm run build' in frontend directory.")
        sys.exit(1)

    # Start Flask in a background thread
    t = threading.Thread(target=start_server)
    t.daemon = True
    t.start()

    # Wait a moment for server to start
    sleep(1)

    # configure webview
    # Use Edge (WebView2) on Windows implicitly
    webview.create_window(
        'Clara - AI Companion', 
        'http://localhost:5000',
        width=1280,
        height=800,
        min_size=(800, 600)
    )
    
    print("Launching Window...")
    webview.start()
