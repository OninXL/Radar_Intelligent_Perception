"""
CenterFusion torchvision DCNv2 的ONNX导出桥接脚本
自定义算子仅保留窄边界：offset预测、split/concat、sigmoid仍使用标准ONNX算子
TensorRT插件仅需实现调制可变形卷积核心计算逻辑
"""
from torch.onnx import register_custom_op_symbolic, symbolic_helper

# 自定义算子域、算子名、版本号
CUSTOM_DOMAIN = "com.centerfusion"
CUSTOM_OP_TYPE = "ModulatedDeformConv"
CUSTOM_OP_VERSION = 1
TORCHVISION_DCN_OP = "torchvision::deform_conv2d"

def _int_argument(value, name):
    """解析ONNX符号图中常量整数参数，DCN超参必须是静态常量"""
    try:
        return int(symbolic_helper._parse_arg(value, "i"))
    except Exception as exc:
        raise RuntimeError(f"{TORCHVISION_DCN_OP}: {name} 必须为常量整数") from exc

def _static_output_type(input_value, weight, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w):
    """计算DCN输出静态NCHW形状，给下游ONNX节点保留shape元信息"""
    input_shape = symbolic_helper._get_tensor_sizes(input_value)
    weight_shape = symbolic_helper._get_tensor_sizes(weight)
    if (
        input_shape is None
        or weight_shape is None
        or len(input_shape) != 4
        or len(weight_shape) != 4
        or any(dim is None for dim in input_shape + weight_shape)
    ):
        return None
    batch, _, input_h, input_w = input_shape
    output_channels, _, kernel_h, kernel_w = weight_shape
    # 标准卷积输出尺寸计算公式，DCN输出尺寸计算逻辑和普通卷积一致
    output_h = (input_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    output_w = (input_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    return input_value.type().with_sizes([batch, output_channels, output_h, output_w])


def _kernel_size_from_weight(weight):
    """从静态卷积权重获取 kernel 尺寸，避免 TensorRT creator 依赖默认值。"""
    weight_shape = symbolic_helper._get_tensor_sizes(weight)
    if weight_shape is None or len(weight_shape) != 4:
        raise RuntimeError(f"{TORCHVISION_DCN_OP}: weight 必须具有静态 OIHW shape")
    kernel_h, kernel_w = weight_shape[2:]
    if kernel_h is None or kernel_w is None:
        raise RuntimeError(f"{TORCHVISION_DCN_OP}: kernel 尺寸必须静态确定")
    return int(kernel_h), int(kernel_w)

def deform_conv2d_symbolic(
    graph,
    input_value,
    weight,
    offset,
    mask,
    bias,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    groups,
    offset_groups,
    use_mask,
):
    """符号映射：将torchvision::deform_conv2d映射为本项目TensorRT插件对应的自定义算子"""
    # 提取DCN的静态超参
    stride_h = _int_argument(stride_h, "stride_h")
    stride_w = _int_argument(stride_w, "stride_w")
    pad_h = _int_argument(pad_h, "pad_h")
    pad_w = _int_argument(pad_w, "pad_w")
    dilation_h = _int_argument(dilation_h, "dilation_h")
    dilation_w = _int_argument(dilation_w, "dilation_w")
    groups = _int_argument(groups, "groups")
    offset_groups = _int_argument(offset_groups, "offset_groups")
    use_mask = _int_argument(use_mask, "use_mask")
    kernel_h, kernel_w = _kernel_size_from_weight(weight)

    # CenterFusion固定使用带mask的调制可变形卷积（DCNv2）
    if not use_mask:
        raise RuntimeError("CenterFusion DCN导出要求 use_mask=True")

    # 在ONNX图插入自定义算子节点，传入张量输入与属性参数
    result = graph.op(
        f"{CUSTOM_DOMAIN}::{CUSTOM_OP_TYPE}",
        input_value,
        offset,
        mask,
        weight,
        bias,
        kernel_h_i=kernel_h,
        kernel_w_i=kernel_w,
        stride_h_i=stride_h,
        stride_w_i=stride_w,
        pad_h_i=pad_h,
        pad_w_i=pad_w,
        dilation_h_i=dilation_h,
        dilation_w_i=dilation_w,
        groups_i=groups,
        offset_groups_i=offset_groups,
        use_mask_i=use_mask,
    )
    # 绑定输出张量shape类型信息，保证ONNX模型shape推导正常
    output_type = _static_output_type(
        input_value, weight, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w
    )
    if output_type is not None:
        result.setType(output_type)
    return result

def register_deform_conv2d_symbolic(opset):
    """注册DCN符号函数，PyTorch导出ONNX时，遇到torchvision::deform_conv2d自动替换为自定义算子"""
    register_custom_op_symbolic(TORCHVISION_DCN_OP, deform_conv2d_symbolic, opset)
