def get_dataset(config, *, visualize=False):
    if config.NAME == 'see_everything_everytime_dataset':
        from seeme.datasets.seeme_dvs_dataset import get_seeme_dvs_see600k_dataset
        datasets = get_seeme_dvs_see600k_dataset(root=config.root, in_frames=getattr(config, 'in_frames', 1), crop_h=config.crop_h, crop_w=config.crop_w, ev_rep_cfg=config.event_representation_config, sample_step=config.sample_step, test_sample_step=getattr(config, 'test_sample_step', None), require_eligible=getattr(config, 'require_eligible', False), reference_only=getattr(config, 'reference_only', False), baseline_centers=getattr(config, 'baseline_centers', False), common_window_frames=getattr(config, 'common_window_frames', None), testing_only=getattr(config, 'testing_only', False), testing_anchor_start=getattr(config, 'testing_anchor_start', None), event_window_frames=getattr(config, 'event_window_frames', None), all_groups_as_testing=getattr(config, 'all_groups_as_testing', False), infer_exposure_state_from_brightness=getattr(config, 'infer_exposure_state_from_brightness', False))
        if getattr(config, 'scene_memory', False):
            from seeme.datasets.evtone_history import with_history
            history_mode = getattr(config, 'history_mode', 'luma')
            history_steps = getattr(config, 'history_steps', 8)
            train, test = datasets
            return (with_history(train, mode=history_mode, steps=history_steps, exposure_aug=getattr(config, 'exposure_aug', None)), with_history(test, mode=history_mode, steps=history_steps))
        return datasets
    if config.NAME == 'seeme_hvs':
        from seeme.datasets.seeme_hvs_dataset import get_seeme_hvs_aplex_dataset
        return get_seeme_hvs_aplex_dataset(config, visualize=visualize)
    raise ValueError(f'Unknown dataset: {config.NAME}')
