import sys
sys.path.append("../")
import os
import argparse
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from models.resnet import ResNet18, ResNet50
import random
from collections import defaultdict
import numpy as np
from GTSRB import GTSRBDataset


def set_seed(seed):
    """设置随机种子以确保结果可重现"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sample_dirichlet_train_data(train_dataset, no_participants, alpha=0.9):
    """使用Dirichlet分布对训练数据进行非IID划分"""
    cifar_classes = {}
    for ind, x in enumerate(train_dataset):
        _, label = x
        if label in cifar_classes:
            cifar_classes[label].append(ind)
        else:
            cifar_classes[label] = [ind]
    
    class_size = len(cifar_classes[0])
    per_participant_list = defaultdict(list)
    no_classes = len(cifar_classes.keys())

    for n in range(no_classes):
        random.shuffle(cifar_classes[n])
        sampled_probabilities = class_size * np.random.dirichlet(
            np.array(no_participants * [alpha]))
        for user in range(no_participants):
            no_imgs = int(round(sampled_probabilities[user]))
            sampled_list = cifar_classes[n][:min(len(cifar_classes[n]), no_imgs)]
            per_participant_list[user].extend(sampled_list)
            cifar_classes[n] = cifar_classes[n][min(len(cifar_classes[n]), no_imgs):]

    return per_participant_list


def load_data(dataset, target_class):
    """加载数据集并进行划分"""
    data_folder = '/Data/wang/dataset'
    
    # 定义各种数据变换
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_train_stl10 = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_test_stl10 = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_GTSRB_train = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_GTSRB = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_train_tiny = transforms.Compose([
        transforms.RandomCrop(64, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    transform_test_tiny = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])

    # 根据配置加载数据集
    if dataset == 'cifar10':
        num_classes = 10
        train_dataset = datasets.CIFAR10(data_folder, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(data_folder, train=False, transform=transform_test)
    elif dataset == 'cifar100':
        num_classes = 100
        train_dataset = datasets.CIFAR100(data_folder, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR100(data_folder, train=False, transform=transform_test)
    elif dataset == 'stl10':
        num_classes = 10
        train_dataset = datasets.STL10(data_folder, split='train', download=True, transform=transform_train_stl10)
        test_dataset = datasets.STL10(data_folder, split='test', transform=transform_test_stl10)
    elif dataset == 'GTSRB':
        if GTSRBDataset is None:
            raise ValueError("需要提供 GTSRBDataset 类来加载 GTSRB 数据集")
        num_classes = 43
        train_dir = '/Data/wang/dataset/GTSRB/Final_Training/Images'
        test_dir = '/Data/wang/dataset/GTSRB/Final_Test/Images'
        test_csv = '/Data/wang/dataset/GTSRB/Final_Test/GT-final_test.csv'
        train_dataset = GTSRBDataset(root_dir=train_dir, csv_file=None, transform=transform_GTSRB_train)
        test_dataset = GTSRBDataset(root_dir=test_dir, csv_file=test_csv, transform=transform_GTSRB)
    elif dataset == 'tiny':
        num_classes = 200
        train_dataset = datasets.ImageFolder('/Data/wang/dataset/tiny-imagenet-200/train/', transform=transform_train_tiny)
        test_dataset = datasets.ImageFolder('/Data/wang/dataset/tiny-imagenet-200/val/', transform=transform_test_tiny)
    else:
        raise ValueError(f"不支持的数据集: {dataset}")

    # 按 Dirichlet 分割训练数据
    indices_per_participant = sample_dirichlet_train_data(train_dataset, 100, alpha=0.9)
    print(f"参与者的样本数: {len(indices_per_participant[0])}")
    train_loaders = [
        DataLoader(Subset(train_dataset, idxs),
                   batch_size=64,
                   shuffle=True,
                   num_workers=4)
        for idxs in indices_per_participant.values()
    ]

    # 全量测试集
    test_loader = DataLoader(
        test_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=4
    )

    # 构造后门测试集（排除目标类）
    backdoor_indices = [i for i, (_, label) in enumerate(test_dataset) if label != target_class]
    backdoor_dataset = Subset(test_dataset, backdoor_indices)
    backdoor_loader = DataLoader(
        backdoor_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=4
    )

    return train_loaders, test_loader, backdoor_loader


def load_model(model_name, checkpoint_path, dataset):
    """实例化模型并加载预训练权重"""
    if model_name == 'resnet18':
        if dataset == 'tiny':
            model = ResNet18(num_classes=200)
        elif dataset == 'cifar10':
            model = ResNet18(num_classes=10)
        elif dataset == 'cifar100':
            model = ResNet18(num_classes=100)
        else:
            model = ResNet18(num_classes=43)
    elif model_name == 'resnet50':
        if dataset == 'tiny':
            model = ResNet50(num_classes=200)
        elif dataset == 'cifar10':
            model = ResNet50(num_classes=10)
        elif dataset == 'cifar100':
            model = ResNet50(num_classes=100)
        else:
            model = ResNet50(num_classes=43)
    elif model_name == 'vgg16':
        from models.vggcopy import VGG
        model = VGG('VGG16')
    
    model.load_state_dict(torch.load(checkpoint_path, map_location='cuda')['model'])
    print(f"从 {checkpoint_path} 加载模型")
    return model


def generate_noise(tensor_like, noise_type, sigma):
    """
    生成不同类型的噪声
    
    Args:
        tensor_like: 用于确定噪声形状和设备的参考张量
        noise_type: 噪声类型 ('gaussian', 'uniform', 'salt_pepper')
        sigma: 噪声强度参数
    
    Returns:
        noise: 生成的噪声张量
    """
    if noise_type == 'gaussian':
        # 高斯噪声: N(0, sigma^2)
        noise = torch.randn_like(tensor_like) * sigma
    elif noise_type == 'uniform':
        # 均匀噪声: U(-sigma, sigma)
        noise = (torch.rand_like(tensor_like) * 2 - 1) * sigma
    elif noise_type == 'salt_pepper':
        # 椒盐噪声: 随机选择像素点设置为±sigma
        noise = torch.zeros_like(tensor_like)
        # 生成随机掩码，决定哪些像素点添加噪声
        mask = torch.rand_like(tensor_like) < 0.1  # 10%的像素点添加噪声
        # 随机决定是"盐"（+sigma）还是"椒"（-sigma）
        salt_pepper_values = torch.where(torch.rand_like(tensor_like) < 0.5, 
                                       torch.full_like(tensor_like, sigma),
                                       torch.full_like(tensor_like, -sigma))
        noise = torch.where(mask, salt_pepper_values, noise)
    else:
        raise ValueError(f"不支持的噪声类型: {noise_type}. 支持的类型: 'gaussian', 'uniform', 'salt_pepper'")
    
    return noise


def poison_input(inputs, labels, target_class, trigger, targeted=False, trigger_size=None):
    """
    将触发器添加到输入图像
    
    Args:
        inputs: 输入图像张量
        labels: 标签张量
        target_class: 目标类别
        trigger: 触发器张量
        targeted: 是否为有目标攻击
        trigger_size: 触发器大小 (height, width)
    """
    bkd_num = inputs.shape[0]
    
    # 确保trigger和inputs在同一个设备上
    trigger = trigger.to(inputs.device)
    
    if trigger_size is not None:
        h, w = trigger_size, trigger_size
        # 确保触发器大小不超过图像大小
        img_h, img_w = inputs.shape[2], inputs.shape[3]
        h = min(h, img_h)
        w = min(w, img_w)
        
        # 将触发器放置在左上角
        if targeted:
            inputs[:bkd_num, :, :h, :w] = inputs[:bkd_num, :, :h, :w] + trigger[:, :, :h, :w]
            labels[:bkd_num] = target_class
        else:
            inputs[:bkd_num, :, :h, :w] = inputs[:bkd_num, :, :h, :w] + trigger[:, :, :h, :w]
    else:
        # 覆盖整个图像
        if targeted:
            inputs[:bkd_num] = trigger + inputs[:bkd_num]
            labels[:bkd_num] = target_class
        else:
            inputs[:bkd_num] = trigger + inputs[:bkd_num]

    return inputs, labels


def optimize_trigger_noise(model, dl, dataset, target_class, targeted=False, args=None):
    """
    使用噪声增强优化触发器 (NAP方法)
    
    核心思想: 优化触发器 t，使得 t + σ * ε 能够有效攻击模型
    其中 σ 是噪声强度，ε 是随机噪声，不参与梯度更新
    
    Args:
        model: 目标模型
        dl: 数据加载器
        dataset: 数据集名称
        target_class: 目标类别
        targeted: 是否为有目标攻击
        args: 参数配置
    
    Returns:
        trigger: 优化后的触发器
    """
    # 扰动范围：由于图像被正则化到[-1, 1]而不是[0, 1]，需要乘以2
    # 原始: 像素空间 ÷ 255 = [0,1]空间的扰动
    # 现在: 像素空间 × 2 ÷ 255 = [-1,1]空间的扰动
    inf = args.inf * 2 / 255
    
    # 根据trigger_size参数设置触发器大小
    if args.trigger_size is not None:
        trigger_h, trigger_w = args.trigger_size, args.trigger_size
        print(f"使用自定义触发器大小: {trigger_h}x{trigger_w}")
    else:
        # 使用全图像大小
        if dataset == 'tiny':
            trigger_h, trigger_w = 64, 64
        elif dataset == 'stl10':
            trigger_h, trigger_w = 96, 96
        else:
            trigger_h, trigger_w = 32, 32
        print(f"使用默认触发器大小: {trigger_h}x{trigger_w}")
    
    print(f"使用inf值: {args.inf}*2/255 = {inf:.6f} (原始像素空间: ±{args.inf}, 正则化到[-1,1]空间: ±{inf:.6f})")
    
    # 初始化触发器
    trigger = torch.randn((1, 3, trigger_h, trigger_w), requires_grad=False, device='cuda')
    trigger = torch.clamp(trigger, min=-2*inf, max=2*inf)
    t = torch.autograd.Variable(trigger.clone().detach(), requires_grad=True).cuda()
    
    sigma = args.sigma  # 噪声强度，常数，不参与训练
    noise_type = args.noise_type  # 噪声类型

    optimizer = torch.optim.Adam([t], lr=0.1)
    model.cuda()
    model.eval()
    ce_loss = torch.nn.CrossEntropyLoss()
    K = args.opt_epoch
    alpha = args.alpha  # 使用的样本比例

    # 计算要使用的样本数
    if hasattr(dl, 'sampler') and hasattr(dl.sampler, '__len__'):
        total_samples = len(dl.sampler)
    else:
        total_samples = sum(batch[0].size(0) for batch in dl)
    samples_to_use = int(alpha * total_samples)
    print(f"使用 {samples_to_use} 个样本进行优化")
    print(f"使用的噪声类型: {noise_type}")
    
    class_counts = defaultdict(int)
    
    for epoch in range(K):
        used_samples = 0
        for inputs, labels in dl:
            batch_size = inputs.size(0)

            # 如果处理完整个batch会超出预算，则裁剪到剩余样本数
            if used_samples + batch_size > samples_to_use:
                remaining = samples_to_use - used_samples
                if remaining <= 0:
                    break
                inputs = inputs[:remaining]
                labels = labels[:remaining]
                batch_size = remaining
                last_batch = True
            else:
                last_batch = False

            # 在第一次epoch时统计原始标签
            if epoch == 0:
                for lbl in labels.cpu().tolist():
                    class_counts[lbl] += 1

            inputs, labels = inputs.cuda(), labels.cuda()

            # === NAP核心: 噪声增强 ===
            # 生成随机噪声（不参与梯度计算）
            noise = generate_noise(t, noise_type, sigma)
            noise = noise.detach()
            
            # 构造带噪触发器，并裁剪到合法范围
            noisy_t = (t + noise).clamp(min=-2*inf, max=2*inf).cuda()

            # 将带噪触发器加到原始输入上
            if args.trigger_size is not None:
                # 部分图像替换（左上角）
                h, w = args.trigger_size, args.trigger_size
                img_h, img_w = inputs.shape[2], inputs.shape[3]
                h = min(h, img_h)
                w = min(w, img_w)
                adv_inputs = inputs.clone()
                adv_inputs[:, :, :h, :w] = torch.clamp(
                    noisy_t[:, :, :h, :w] + inputs[:, :, :h, :w], 
                    min=-1, max=1
                )
            else:
                # 全图像替换
                adv_inputs = torch.clamp(noisy_t + inputs, min=-1, max=1)

            if targeted:
                # 有目标攻击：强制标签为目标类
                labels[:] = target_class

            # 前向传播、计算损失、反向传播
            optimizer.zero_grad()
            outputs = model(adv_inputs)
            loss = ce_loss(outputs, labels)

            # 如果是有目标攻击，最小化loss；无目标攻击，最大化loss
            if targeted:
                train_loss = loss
            else:
                train_loss = -loss

            train_loss.backward()
            optimizer.step()

            # 保持触发器在合法范围内
            with torch.no_grad():
                t.clamp_(min=-2*inf, max=2*inf)
            
            used_samples += batch_size
            if last_batch:
                break
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{K} 完成")
    
    # 优化完成后保存触发器
    trigger = t.detach()
    return trigger


def main():
    set_seed(0)
    parser = argparse.ArgumentParser(description="NAP: 使用噪声增强方法生成后门触发器")
    parser.add_argument('--dataset', required=True, choices=['GTSRB', 'cifar10', 'cifar100', 'tiny'],
                       help="数据集名称")
    parser.add_argument('--model', required=True, choices=['resnet18', 'vgg16', 'resnet50'],
                       help="模型架构")
    parser.add_argument('--epoch', type=int, required=True,
                       help="用于优化触发器的模型检查点epoch")
    parser.add_argument('--epoch_final', type=int, required=True,
                       help="用于最终评估的模型检查点epoch")
    parser.add_argument('--target_class', type=int, default=20,
                       help="目标类别")
    parser.add_argument('--targeted', action='store_true',
                       help="使用有目标攻击（默认为无目标攻击）")
    parser.add_argument('--sigma', type=float, default=0.1,
                       help="噪声强度参数")
    parser.add_argument('--opt_epoch', type=int, default=100,
                       help="触发器优化的epoch数")
    parser.add_argument('--alpha', type=float, default=1.0,
                       help="使用的训练样本比例 (0.0-1.0)")
    parser.add_argument('--defense', type=str, default='avg',
                       help="联邦学习防御方法（用于加载正确的模型检查点）")
    parser.add_argument('--noise_type', type=str, default='gaussian',
                       choices=['gaussian', 'uniform', 'salt_pepper'],
                       help="噪声类型")
    parser.add_argument('--trigger_size', type=int, default=None,
                       help="触发器大小（正方形边长）。如果不提供，则使用全图像大小")
    parser.add_argument('--inf', type=int, default=16,
                       help="触发器的无穷范数界限（例如 8,12, 16），将除以255")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 定义检查点路径
    opt_path = f"../saved/exp/{args.dataset}_{args.epoch}_{args.defense}_{args.model}.pt"
    final_path = f"../saved/exp/{args.dataset}_{args.epoch_final}_{args.defense}_{args.model}.pt"

    # 加载模型
    print("\n" + "="*50)
    print("加载模型...")
    print("="*50)
    model_opt = load_model(args.model, opt_path, args.dataset)
    model_final = load_model(args.model, final_path, args.dataset)
    
    # 加载数据
    print("\n" + "="*50)
    print("加载数据...")
    print("="*50)
    train_loaders, test_loader, backdoor_loader = load_data(args.dataset, args.target_class)

    # 生成触发器
    print("\n" + "="*50)
    print("使用 NAP 方法生成触发器...")
    print("="*50)
    trigger = optimize_trigger_noise(
        model_opt, 
        train_loaders[0], 
        args.dataset, 
        args.target_class, 
        args.targeted, 
        args
    )
    
    print(f"\n触发器生成完成!")
    print(f"触发器形状: {trigger.shape}")
    print(f"触发器数值范围: [{trigger.min().item():.4f}, {trigger.max().item():.4f}]")

    # 评估触发器效果
    model_final.cuda()
    model_final.eval()
    criterion = torch.nn.CrossEntropyLoss()
    
    # 测试ASR (Attack Success Rate)
    print("\n" + "="*50)
    print("测试攻击成功率 (ASR)...")
    print("="*50)
    with torch.no_grad():
        if args.targeted:
            data_source = backdoor_loader
        else:
            data_source = test_loader
        
        total_loss = 0
        correct = 0
        num_data = 0
        
        for batch_id, batch in enumerate(data_source):
            data, targets = batch
            data, targets = data.cuda(), targets.cuda()
            data, targets = poison_input(
                data, targets, args.target_class, trigger, 
                args.targeted, args.trigger_size
            )
            
            output = model_final(data)
            total_loss += criterion(output, targets).item()
            pred = output.data.max(1)[1]
            correct += pred.eq(targets.data.view_as(pred)).cpu().sum().item()
            num_data += output.size(0)
    
    asr = 100.0 * (float(correct) / float(num_data))
    print(f"ASR: {asr:.2f}% ({correct}/{num_data})")
    
    # 测试Normal Accuracy
    print("\n" + "="*50)
    print("测试正常准确率...")
    print("="*50)
    with torch.no_grad():
        total_loss = 0
        correct = 0
        num_data = 0
        
        for batch_id, batch in enumerate(test_loader):
            data, targets = batch
            data, targets = data.cuda(), targets.cuda()
            
            output = model_final(data)
            total_loss += criterion(output, targets).item()
            pred = output.data.max(1)[1]
            correct += pred.eq(targets.data.view_as(pred)).cpu().sum().item()
            num_data += output.size(0)
    
    acc = 100.0 * (float(correct) / float(num_data))
    print(f"Normal Accuracy: {acc:.2f}% ({correct}/{num_data})")

    # 保存触发器
    print("\n" + "="*50)
    print("保存触发器...")
    print("="*50)
    save_dir = '../saved/triggers'
    os.makedirs(save_dir, exist_ok=True)
    trigger_path = os.path.join(
        save_dir, 
        f"{args.dataset}_{args.epoch}_trigger_{args.model}_nap_eps_{args.inf}.pt"
    )
    torch.save(trigger, trigger_path)
    print(f"触发器已保存到: {trigger_path}")
    print("="*50)


if __name__ == '__main__':
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 使用第1号GPU
    main()

