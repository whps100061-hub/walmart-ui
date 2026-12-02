"""GPU detection and explicit runtime selection; never silently ignore a GPU request."""
def runtime_info():
    import torch
    cuda=torch.cuda.is_available()
    return {'torch':torch.__version__,'cuda_build':torch.version.cuda,'cuda_available':cuda,
            'device_name':torch.cuda.get_device_name(0) if cuda else 'CPU',
            'vram_gb':round(torch.cuda.get_device_properties(0).total_memory/1024**3,1) if cuda else 0}


def select_device(request):
    import torch
    if request not in ('auto','cpu','cuda'):raise ValueError('裝置必須是 auto、cpu 或 cuda。')
    available=torch.cuda.is_available()
    if request=='cuda' and not available:
        raise ValueError('已指定 NVIDIA GPU，但此 Python 環境無可用 CUDA。請在 CUDA Python 環境執行 python run_ui.py --gpu，並確認已安裝 CUDA 版 PyTorch 與 NVIDIA 驅動。')
    return torch.device('cuda' if request!='cpu' and available else 'cpu')
