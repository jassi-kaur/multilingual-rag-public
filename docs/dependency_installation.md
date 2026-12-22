# PyTorch Installation Requirement

The `sentence-transformers` package depends on PyTorch (`torch`). The CPU build of PyTorch must therefore be installed before installing this project.

1. Install the locked CPU build:

   ```powershell
   python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   ```

2. Install the project and its declared dependencies afterward.

3. `requirements-lock.txt` records `torch==2.15.0+cpu`.

4. Verify the installation:

   ```powershell
   python -c "import torch; print(torch.__version__)"
   ```

   Expected output:

   ```text
   2.15.0+cpu
   ```

PyTorch is intentionally not declared in `pyproject.toml`. Its installation is handled separately so the CPU-specific build is used.
