"""
ファイル名: goban_recorder/config.py
説明: アプリケーション全体のデバッグ設定・保存フラグの一元管理ファイル
"""

class DebugConfig:
    # 🎛 361分割パッチのディスク保存を制御するフラグ
    # - False: 361分割パッチの保存を行いません
    # - True: "debug_patches/" への361分割パッチ保存を有効にします
    ENABLE_DEBUG_SAVE = False

    # 🎛 受信した 1000x1000 矩形化画像（判定ラベル付き）のディスク保存を制御するフラグ
    # - False: 1000x1000 画像のデバッグ保存を行いません
    # - True: "debug_rectified_1000/" への保存を有効にします
    SAVE_RECTIFIED_DEBUG = False

    # 🎛 不正判定時の直前フレーム・現在フレーム・361交点パッチ一覧保存を制御するフラグ
    # - False: D:\_Down への保存を行いません
    # - True: D:\_Down への診断画像保存を有効にします
    SAVE_INVALID_DEBUG = False

    # 🎛 合格画像（CNNへ渡るフレームおよび同時受信プレビューJPG）のセッション別保存を制御するフラグ
    # - False: D:\_Down\GobanRecorder_Accepted への保存を行いません
    # - True: D:\_Down\GobanRecorder_Accepted への保存を有効にします
    SAVE_ACCEPTED_DEBUG = False

    # 🎛 interference_log.csv 等の干渉ログ出力を制御するフラグ
    # - False: 干渉ログの出力を行いません
    # - True: 干渉ログの出力を有効にします
    SAVE_INTERFERENCE_LOG = False
    