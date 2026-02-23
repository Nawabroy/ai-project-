#!/usr/bin/env python3
"""
Production startup script for Clara AI Backend
Provides both development and production server options
"""

import os
import sys
import subprocess
import argparse
from app import app  # Import the Flask app


def run_development():
    """Run the development server"""
    port = int(os.getenv('FLASK_PORT', 5000))
    debug = os.getenv('FLASK_ENV', 'development') == 'development'
    
    print(f"🚀 Starting Clara AI Backend in development mode...")
    print(f"   Port: {port}")
    print(f"   Debug: {debug}")
    print(f"   Access: http://localhost:{port}")
    print("-" * 50)
    
    app.run(host='0.0.0.0', port=port, debug=debug)


def run_production_gunicorn():
    """Run with Gunicorn production server"""
    import multiprocessing
    
    port = int(os.getenv('FLASK_PORT', 5000))
    workers = int(os.getenv('GUNICORN_WORKERS', multiprocessing.cpu_count() * 2 + 1))
    worker_class = os.getenv('GUNICORN_WORKER_CLASS', 'sync')
    timeout = int(os.getenv('GUNICORN_TIMEOUT', 120))
    bind = os.getenv('GUNICORN_BIND', f'0.0.0.0:{port}')
    
    cmd = [
        'gunicorn',
        '--bind', bind,
        '--workers', str(workers),
        '--worker-class', worker_class,
        '--timeout', str(timeout),
        '--preload',  # Preload app to save memory
        '--access-logfile', '-',  # Log to stdout
        '--error-logfile', '-',   # Log to stdout
        '--log-level', 'info',
        'wsgi:application'
    ]
    
    print(f"🚀 Starting Clara AI Backend with Gunicorn...")
    print(f"   Workers: {workers}")
    print(f"   Binding to: {bind}")
    print(f"   Timeout: {timeout}s")
    print(f"   Access: http://localhost:{port}")
    print("-" * 50)
    
    os.execvp('gunicorn', cmd)


def run_production_uvicorn():
    """Run with Uvicorn production server"""
    port = int(os.getenv('FLASK_PORT', 5000))
    workers = int(os.getenv('UVICORN_WORKERS', 1))  # Flask is WSGI, not ASGI, so 1 worker typically
    host = os.getenv('UVICORN_HOST', '0.0.0.0')
    timeout_keep_alive = int(os.getenv('UVICORN_TIMEOUT_KEEP_ALIVE', 5))
    
    cmd = [
        'uvicorn',
        '--host', host,
        '--port', str(port),
        '--workers', str(workers),
        '--timeout-keep-alive', str(timeout_keep_alive),
        '--log-level', 'info',
        'wsgi:application'
    ]
    
    print(f"🚀 Starting Clara AI Backend with Uvicorn...")
    print(f"   Workers: {workers}")
    print(f"   Binding to: {host}:{port}")
    print(f"   Access: http://{host}:{port}")
    print("-" * 50)
    
    os.execvp('uvicorn', cmd)


def main():
    parser = argparse.ArgumentParser(description='Clara AI Backend Server')
    parser.add_argument('--mode', '-m', choices=['dev', 'development', 'prod', 'production', 'gunicorn', 'uvicorn'], 
                       default='dev', help='Server mode (default: dev)')
    parser.add_argument('--port', '-p', type=int, help='Port to run on')
    
    args = parser.parse_args()
    
    # Override port if specified
    if args.port:
        os.environ['FLASK_PORT'] = str(args.port)
    
    mode = args.mode.lower()
    
    if mode in ['dev', 'development']:
        run_development()
    elif mode in ['gunicorn', 'prod', 'production']:
        run_production_gunicorn()
    elif mode == 'uvicorn':
        run_production_uvicorn()
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)


if __name__ == '__main__':
    main()