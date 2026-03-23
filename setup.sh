#!/bin/bash
# Railway / render / VPS post-install script
# Add this as your build command: bash setup.sh

set -e
echo "Installing Python deps..."
pip install -r requirements.txt

echo "Installing Playwright browsers + system deps..."
playwright install chromium
playwright install-deps chromium

echo "Setup complete."
