# -*- coding: utf-8 -*-
"""configpara 的输出字段命名：存档文本要和界面一致（THETA / ALPHA）。"""

import configpara


def test_makestrforsave_uses_theta_alpha_names():
    para = configpara.configparameters()
    # setconfigparameters(ri, ro, viewy=ALPHA, viewx=THETA, lens)
    para.setconfigparameters(2.0, 1.64, 6.0, 45.0, [1.0, 0.5, 10.0])

    line = para.makestrforsave()

    # THETA 存在 viewx 槽（45.0），ALPHA 存在 viewy 槽（6.0）
    assert "THETA：45.0" in line
    assert "ALPHA：6.0" in line
    assert "坐标X" not in line
    assert "坐标Y" not in line
