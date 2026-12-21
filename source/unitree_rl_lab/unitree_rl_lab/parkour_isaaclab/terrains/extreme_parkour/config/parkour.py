from unitree_rl_lab.parkour_isaaclab.terrains.parkour_terrain_generator_cfg import ParkourTerrainGeneratorCfg
from unitree_rl_lab.parkour_isaaclab.terrains.extreme_parkour import * 
import isaaclab.terrains as terrain_gen

EXTREME_PARKOUR_TERRAINS_CFG = ParkourTerrainGeneratorCfg(
    size=(16.0, 4.0),
    border_width=20.0,
    num_rows=10,
    num_cols=40,
    horizontal_scale=0.08, ## original scale is 0.05, But Computing issue in IsaacLab see this issue in https://github.com/isaac-sim/IsaacLab/issues/2187
    vertical_scale=0.005,
    slope_threshold=1.5,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum= True,
    sub_terrains={
        "parkour_gap": ExtremeParkourGapTerrainCfg(
                        proportion=0.2,
                        apply_roughness=True,
                        x_range = (0.8, 1.5),
                        half_valid_width = (0.6, 1.2),
                        gap_size = '0.1 + 0.7*difficulty'
                        ),
        "parkour_hurdle": ExtremeParkourHurdleTerrainCfg(
                        proportion=0.2,
                        apply_roughness=True,
                        x_range = (1.2, 2.2),
                        half_valid_width = (0.4,0.8),
                        hurdle_height_range= '0.1+0.1*difficulty, 0.15+0.25*difficulty'
                        ),
        "parkour_flat": ExtremeParkourHurdleTerrainCfg(
                        proportion=0.2,
                        apply_roughness=True,
                        apply_flat=True,
                        x_range = (1.2, 2.2),
                        half_valid_width = (0.4,0.8),
                        hurdle_height_range= '0.1+0.1*difficulty, 0.15+0.15*difficulty'
                        ),
        "parkour_step": ExtremeParkourStepTerrainCfg(
                        proportion=0.2,
                        apply_roughness=True,
                        x_range = (0.3,1.5),
                        half_valid_width = (0.5, 1),
                        step_height = '0.1 + 0.35*difficulty'
                        ),
        # "step": StepTerrainCfg(
        #                 proportion=0.2,
        #                 apply_roughness=True,
        #                 x_range = (0.2,0.3),
        #                 half_valid_width = (0.8, 1),
        #                 step_height = '0.1 + 0.05*difficulty'
        #                 ),
        "step2": Step2TerrainCfg(
                        proportion=0.2,
                        apply_roughness=True,
                        x_range = (0.2,0.3),
                        half_valid_width = (0.8, 1),
                        step_height = '0.1 + 0.05*difficulty'
                        ),
        "parkour": ExtremeParkourTerrainCfg(
                        proportion=0.2,
                        apply_roughness=True,
                        x_range  = '-0.1, 0.1+0.3*difficulty',
                        y_range  = '0.2, 0.3+0.1*difficulty',
                        stone_len  = '0.9 - 0.3*difficulty, 1 - 0.2*difficulty',
                        incline_height = '0.25*difficulty',
                        last_incline_height = 'incline_height + 0.1 - 0.1*difficulty'
                        ),
        "parkour_demo": ExtremeParkourDemoTerrainCfg(
                        proportion=0.0,
                        apply_roughness=True,
                        ),

    },
)

WALK_TERRAINS_CFG = ParkourTerrainGeneratorCfg(
    size=(16.0, 4.0),
    border_width=20.0,
    num_rows=10,
    num_cols=40,
    horizontal_scale=0.08, ## original scale is 0.05, But Computing issue in IsaacLab see this issue in https://github.com/isaac-sim/IsaacLab/issues/2187
    vertical_scale=0.005,
    slope_threshold=1.5,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum= True,
    sub_terrains={
        "pure_flat": ExtremeParkourHurdleTerrainCfg(
            proportion=0.1,
            # 关闭所有特征以生成完全平整的地形
            apply_roughness=False,  # 关闭粗糙度
            apply_flat=True,         # 使用平地逻辑
            x_range=(1.0, 1.1),      # 无障碍间隔（或设为很大）
            half_valid_width=(0.8, 0.8), # 足够宽的赛道
            # 关键：将障碍物高度范围设为 0
            hurdle_height_range='0.0, 0.0' 
        ),

        # "parkour_flat": ExtremeParkourHurdleTerrainCfg(
        #                 proportion=0.2,
        #                 apply_roughness=True,
        #                 apply_flat=True,
        #                 x_range = (1.2, 2.2),
        #                 half_valid_width = (0.4,0.8),
        #                 hurdle_height_range= '0.1+0.1*difficulty, 0.15+0.15*difficulty'
        #                 ),

    },
)

WALK_TERRAINS_CFG2 = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        #     proportion=0.1, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        # ),
        # "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        #     proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        # ),
        # "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        #     proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        # ),
        # "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        #     proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0
        # ),
        # "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
        #     proportion=0.2,
        #     step_height_range=(0.05, 0.23),
        #     step_width=0.3,
        #     platform_width=3.0,
        #     border_width=1.0,
        #     holes=False,
        # ),
        # "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        #     proportion=0.2,
        #     step_height_range=(0.05, 0.23),
        #     step_width=0.3,
        #     platform_width=3.0,
        #     border_width=1.0,
        #     holes=False,
        # ),
    },
)

# aliengo_walk 等价纯平地地形（复用本项目 ParkourTerrainGenerator 管线，单块巨大连续平面）
FLAT_TERRAINS_CFG = ParkourTerrainGeneratorCfg(
    size=(96.0, 96.0),
    border_width=0.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.0,
    difficulty_range=(0.0, 0.0),
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "pure_flat": ExtremeParkourHurdleTerrainCfg(
            proportion=1.0,
            apply_roughness=False,
            apply_flat=True,
            platform_len=0.0,
            platform_height=0.0,
            x_range=(1.0, 1.1),
            half_valid_width=(0.8, 0.8),
            hurdle_height_range='0.0, 0.0',
        ),
    },
)