# Create and activate venv
py -3.11 -m venv venv
.\venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip

# Install PyTorch (CPU version for compatibility)
pip install torch torchvision torchaudio

# Install PyTorch Geometric
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html

# Install other dependencies
pip install pyflyt gymnasium numpy pyyaml matplotlib seaborn tensorboard tqdm


Write-Host "`nSetup complete! Virtual environment is ready."