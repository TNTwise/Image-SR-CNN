from patchify_image import create_patches
if __name__ == '__main__':
    create_patches(
        ['../datasets/T91'],
        '../datasets/t91_hr_patches',
        '../datasets/t91_lr_patches'
    )