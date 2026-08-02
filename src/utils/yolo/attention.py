from ultralytics.nn.attention.attention import ParallelPolarizedSelfAttention
from ultralytics.nn.attention.attention import CoordinateAttention
from ultralytics.nn.attention.attention import EfficientChannelAttention
from ultralytics.nn.attention.attention import EfficientMultiScaleAttention
from ultralytics.nn.attention.attention import SimpleAttentionModule

def add_attention(model):
    at0 = model.model.model[4]
    n0 = at0.cv2.conv.out_channels
    at0.attention = SimpleAttentionModule(n0)

    at1 = model.model.model[6]
    n1 = at1.cv2.conv.out_channels
    at1.attention = SimpleAttentionModule(n1)

    at2 = model.model.model[8]
    n2 = at2.cv2.conv.out_channels
    at2.attention = SimpleAttentionModule(n2)
    return model
