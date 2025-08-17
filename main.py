import torch

def main():
    print("Hello from py-test!")

    print(help(torch.utils.data.Dataset))
    
    # try:
    #     import torch
    #     print(f"PyTorch 版本: {torch.__version__}")
    #     print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    #     if torch.cuda.is_available():
    #         print(f"CUDA 版本: {torch.version.cuda}")
    #     print("PyTorch 安装成功！")
    # except ImportError:
    #     print("错误: 无法导入 PyTorch，请检查是否正确安装")
    # except Exception as e:
    #     print(f"错误: {e}")


if __name__ == "__main__":
    main()
