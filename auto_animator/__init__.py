bl_info = {
    "name": "Auto Animator",
    "author": "Fahadub",
    "version": (1, 5, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > Auto Animator",
    "description": "Detects the model type, builds a skeleton, adds up to 16 animations and exports GLB (full size, or a light copy for games)",
    "category": "Animation",
}


def register():
    from . import aa_ui
    aa_ui.register()


def unregister():
    from . import aa_ui
    aa_ui.unregister()
