import acl

# acl初始化
def init_acl(device_id):
    acl.init()
    ret = acl.rt.set_device(device_id)  # 指定运算的Device
    if ret:  # 若指定出错，则抛出异常
        raise RuntimeError(ret)
    context, ret = acl.rt.create_context(device_id)  # 显式创建一个Context
    if ret:  # 若创建出错，则抛出异常
        raise RuntimeError(ret)
    print('Init ACL Successfully')
    return context

# acl 去初始化
def deinit_acl(context, device_id):
    ret = acl.rt.destroy_context(context)  # 释放 Context
    if ret:  # 若释放出错，则抛出异常
        raise RuntimeError(ret)
    ret = acl.rt.reset_device(device_id)  # 释放Device
    if ret:  # 若释放出错，则抛出异常
        raise RuntimeError(ret)
    ret = acl.finalize()  # 去初始化
    if ret:  # 若去初始化出错，则抛出异常
        raise RuntimeError(ret)
    print('Deinit ACL Successfully')