"""Reuse the reviewed per-family controls; expose only the active ones."""
from dataclasses import replace
from functools import cache

from .block_spec import BLOCK_REGISTRY, ParamSpec
from .fit_windows import window_params
from .kernels.toolbox_background import SOLVER_DEFAULTS
from .vacuum_zlp import params_for_vacuum
from .zlp_models import MODELS, UNIFIED, model_of
from .zlp_toolbox import params_for


def _number(name, label, value, low, high=None, step=None):
    return ParamSpec(name, label, kind='number', default=value, min_val=low, max_val=high, step=step, advanced=True)


def _choice(name, label, options, description):
    return ParamSpec(name, label, kind='select', default=options[0][0],
                     options=[dict(value=k, label=v) for k, v in options], description=description)


POWER = [
    _choice('power_mode', '幂律形式', [('single', '单幂 · 原算法'), ('mixture', '非负组合 · 2 / 3 / 4 次逆幂')],
            '组合模式仅用于正能侧下降翼。选两个分开的背景窗，每窗需有正计数，零计数保留。'),
    _number('mixture_steps', '组合迭代上限', 60, 2, 100, 1),
    ParamSpec('wing_review', '比较先均后扣和先扣后均', kind='checkbox', default=False,
              description='仅接保留 q 的核心选段，使用手动正侧双窗、关闭修正。主输出仍为逐 q 净谱。'),
]


PEAK = [
    _choice('local_fit', '局部拟合', [('scale', '仅缩放 · 原算法'), ('robust', '稳健振幅'),
                                  ('shift', '稳健振幅 + 峰心'), ('width', '稳健振幅 + 峰心 + 峰宽')],
            '局部拟合不移动原谱。位移按通道限制，两翼等比例伸缩；需有足够的双侧锚点。'),
    ParamSpec('pearson_by_q', '按 q 独立定形', kind='checkbox', default=False,
              description='同一 q 内共享峰形，再逐谱微调；仍共用能窗，不拼接、不混合不同 q。'),
    _choice('peak_shape', '基础峰形', [('classic', 'Pearson VII'), ('flat', '广义平顶'),
                                    ('auto', '按锚点误差选型')],
            '自动在均谱上比较两种固定指数的稳健目标；不读取保护区，不代表物理鉴定。'),
    _number('flat_beta', '平顶指数 β', 4., 2., 8.),
    _number('local_shift_ch', '最大峰心微调（通道）', 5., .01, 100.),
    _number('local_width_ratio', '最大宽度倍率（下限取倒数）', 1.4, 1.000001, 3.),
    _number('local_steps', '局部拟合迭代上限', 8, 1, 50, 1),
]


REFINEMENT = [
    _choice('spline_loss', '锚点目标', [('log', '正值对数比 · 原算法'), ('counts', '计数偏差 · 含零计数')],
            '计数模式仅用于非负计数型数据。按连续区间平衡权重，不把零当作缺测。'),
    ParamSpec('upper_windows', '保护区内单向上界 (meV)', kind='windows', default='',
              description='留空严格隔离；只在选定保护段按组检查显著过扣，信号可影响上界，不再是独立留出区。'),
    _number('upper_channels', '上界分组最少通道数', 7, 3, 501, 1),
    _number('count_score_cap', '计数相对偏差上限', 3., 1., 100.),
    ParamSpec('quiet_windows', '零净谱区 (meV)', kind='windows', default='',
              description='可选；仅标记确信没有信号的能区，增加修正锚点。不能与保护区重叠。'),
    ParamSpec('guard_negative', '抑制显著负偏', kind='checkbox', default=False,
              description='仅在非保护区使用单边软惩罚，不截断有符号残差。'),
    ParamSpec('monotone_tail', '鼓励两翼向外衰减', kind='checkbox', default=False,
              description='相对能量零点的软约束，不保证严格单调；不适合有仪器肩峰的谱。'),
    _number('spline_nodes', '修正节点数', 8, 4, 32, 1),
    _number('spline_smooth', '节点曲率惩罚', 1., 0.),
    _number('spline_ridge', '偏离基础模型惩罚', .1, 1.e-8),
    _number('spline_ratio', '最大修正倍率（下限取倒数）', 1.25, 1.000001, 10),
    _number('spline_steps', '约束迭代上限', 8, 1, 100, 1),
    _number('quiet_weight', '零净谱区锚点权重', 3., 1.e-8),
    _number('negative_weight', '负偏惩罚', 2., 0.),
    _number('negative_sigma', '负偏容忍倍数 σ', 3., 0.),
    _number('noise_level', '噪声 σ（原强度单位；0 自动）', 0., 0.),
    _number('monotone_weight', '向外回升惩罚', 5., 0.),
]


def solver_name(model, name):
    return model.replace('-', '_') + '_' + name


@cache
def _family_specs():
    from .blocks.spectral_blocks import PEARSON_BACKGROUND
    shared = {s.name for s in window_params()}
    families = {}
    for model in MODELS:
        if model == 'pearson':
            specs = [*PEARSON_BACKGROUND.params, *PEAK]
        elif model == 'vacuum':
            specs = params_for_vacuum()
        else:
            specs = params_for(model)
            if model == 'power':
                specs.extend(POWER)
        for spec in specs:
            if spec.name in shared or spec.name.endswith('_pct'):
                continue
            # The three solvers have incompatible parameter vectors and bounds.
            if spec.name in SOLVER_DEFAULTS.get(model, {}):
                spec = replace(spec, name=solver_name(model, spec.name))
            if spec.name not in families:
                families[spec.name] = (spec, set())
            families[spec.name][1].add(model)
    return families


def parameters():
    windows = window_params()
    mode = next(s for s in windows if s.name == 'window_mode')
    mode.options[-1]['label'] = '自动 · 均谱多尺度避峰'
    return [ParamSpec('fit_model', '背景函数', kind='select', default='pearson',
                      options=[dict(value=k, label=v[1]) for k, v in MODELS.items()]),
            *windows,
            ParamSpec('protect_windows', '信号保护区 (meV)', kind='windows', default='',
                      description='可选；从基础拟合和修正的数据项中排除，仍保留净谱。'),
            ParamSpec('refine', '多点约束修正', kind='checkbox', default=False,
                      description='在基础函数上拟合平滑对数倍率，仅输出拟合窗最外缘之间的结果。'),
            *REFINEMENT, *(spec for spec, _ in _family_specs().values())]


def present(spec, values):
    """Project a detached spec for the active model without changing the recipe."""
    name = spec['name']
    model = model_of(UNIFIED, values)
    mixture = model == 'power' and values.get('power_mode') == 'mixture'
    if name == 'fit_model':
        spec['section'] = '函数设置'
        # The legacy definition owns each base formula; don't maintain eight
        # more copies of them in the inspector or in JavaScript.
        spec['description'] = ('B(E) = Σ Aᵣ (E / Eₛ)⁻ʳ，r = 2, 3, 4，Aᵣ ≥ 0；只估计正能侧连续背景，不拟合峰核。'
                               if mixture else BLOCK_REGISTRY[MODELS[model][0]].summary.split('。', 1)[0])
    elif name in _family_specs():
        if name == 'weight_mode':
            spec['section'] = '显示'
            return True
        if model not in _family_specs()[name][1]:
            return False
        if name in ('mixture_steps', 'wing_review') and not mixture:
            return False
        if mixture and (name in ('max_nfev', 'boundary_fraction') or
                        name.startswith('power_') and name != 'power_mode'):
            return False
        if name == 'norm_mode':
            spec['section'] = '显示'
            return not values.get('refine') and values.get('local_fit', 'scale') == 'scale'
        if name == 'pearson_by_q' and values.get('local_fit') == 'scale':
            return False
        if name == 'peak_shape' and values.get('peak_shape') != 'classic':
            spec['description'] = '平顶：C + A·[1 + (2^(1/m)−1) |2(E−μ)/w|^β]^(−m)。' + spec['description']
        if name == 'flat_beta' and values.get('peak_shape') == 'classic':
            return False
        if name.startswith('local_') and name != 'local_fit':
            mode = values.get('local_fit')
            if mode == 'scale' or name == 'local_shift_ch' and mode == 'robust' or name == 'local_width_ratio' and mode != 'width':
                return False
        if name == 'energy_scale_mev' and model == 'toolbox-pearson':
            return False
        if name != 'power_mode' and name.startswith(solver_name(model, '')):
            spec['description'] = spec['description'].replace('本谱最大值', '本谱非排除区最大值')
        if model == 'vacuum':
            if name in ('max_gamma_mev', 'max_sigma_mev', 'initial_gamma_mev', 'initial_sigma_mev', 'padding_factor'):
                return values.get('vacuum_mode') == 'voigt'
            if name in ('zlp_subchannel', 'zlp_resampling') and not values.get('template_align'):
                return False
        spec['section'] = '函数设置'
    elif name in ('window_mode', 'primary_windows', 'protect_windows'):
        spec['section'] = '能量区间'
    elif name == 'refine' or any(s.name == name for s in REFINEMENT):
        spec['section'] = '可选约束'
        if name != 'refine' and not values.get('refine'):
            return False
        if name in ('negative_weight', 'negative_sigma', 'noise_level') and not values.get('guard_negative'):
            return False
        if name == 'count_score_cap' and values.get('spline_loss') != 'counts':
            return False
        if name in ('upper_windows', 'upper_channels'):
            if not values.get('guard_negative') or values.get('spline_loss') != 'counts':
                return False
            if name == 'upper_channels' and not values.get('upper_windows'):
                return False
        if name == 'noise_level' and values.get('spline_loss') == 'counts':
            spec['label'] = '每通道噪声 σ（0 按计数估计）'
        if name == 'guard_negative' and values.get('spline_loss') == 'counts':
            spec['description'] = '默认不读取保护区；另填单向上界区间才允许按组检查保护段。'
        if name == 'monotone_weight' and not values.get('monotone_tail'):
            return False
        if name == 'quiet_weight' and not values.get('quiet_windows'):
            return False
        if name == 'spline_steps' and values.get('spline_loss') != 'counts' and not (values.get('monotone_tail') or values.get('guard_negative')):
            spec['label'] = '缺测时修正迭代上限'
    elif name.startswith('auto_'):
        if name == 'auto_smooth_channels':
            spec['label'] = '多尺度避峰参考跨度（奇数通道）'
        return values.get('window_mode') == 'auto'
    elif name == 'default_half_channels':
        return values.get('window_mode') != 'manual'
    elif spec['tier'] == 'light':
        spec['section'] = '显示'
    return True
