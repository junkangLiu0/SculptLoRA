def get_model(model_name, args):
    name = model_name.lower().replace("-", "").replace("_", "")
    if name != "sculptlora":
        raise ValueError(f"Unknown model: {model_name}; this package contains SculptLoRA only")
    from methods.sculptlora import Learner
    return Learner(args)
