"""ZLP model identity shared by graph, inspector, preview and computation."""

UNIFIED = 'zlp_fit'
MODELS = {
    'pearson': ('pearson_background', 'Pearson VII · 均谱定形，局部缩放'),
    'toolbox-pearson': ('zlp_toolbox_pearson', 'Toolbox Pearson · 逐谱'),
    'exppoly2': ('zlp_exppoly2', 'ExpPoly 2 · 二阶指数多项式'),
    'exppoly3': ('zlp_exppoly3', 'ExpPoly 3 · 三阶指数多项式'),
    'exppoly4': ('zlp_exppoly4', 'ExpPoly 4 · 四阶指数多项式'),
    'power': ('zlp_power', 'Power · 正能侧幂律'),
    'exp2': ('zlp_exp2', 'Exp2 · 双指数'),
    'vacuum': ('zlp_vacuum', '真空模板 · 直接或 Voigt'),
}
LEGACY = {bid: model for model, (bid, _) in MODELS.items()}


def model_of(block, params):
    if block != UNIFIED:
        return LEGACY.get(block)
    name = params.get('fit_model', 'pearson')
    if name not in MODELS:
        raise ValueError('未知零峰拟合函数')
    return name


def clean_reference(params):
    # Inactive vacuum data must not create a hidden graph edge or upload dependency.
    if model_of(UNIFIED, params) != 'vacuum':
        params.update(ref_node_id='', vacuum_dataset_key='')
