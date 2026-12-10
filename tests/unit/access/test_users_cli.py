"""Lệnh quản trị khai báo phòng ban (python -m src.access.users): lớp dòng lệnh trên Registrations.
Chỉ dùng thư mục cấu hình tạm; không bao giờ chạm config/access/nguoi_dung.csv thật."""

import shutil

import pytest

from src.access import users as cli
from src.access.policy import load_policy
from src.access.registration import CHO_DUYET, DA_DUYET, TU_CHOI, Registrations
from src.config import settings

from conftest import ROOT


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    d = tmp_path / "access"
    d.mkdir()
    for name in ("phong_ban.yaml", "vai_tro.yaml"):
        shutil.copy(ROOT / "config" / "access" / name, d / name)
    (d / "nguoi_dung.csv").write_text("email,ho_ten,phong,vai_tro,xem_them\n", encoding="utf-8")
    (d / "cap_rieng.csv").write_text("email,doc_id,ghi_chu\n", encoding="utf-8")
    reg = tmp_path / "khai_bao.json"
    monkeypatch.setattr(settings.agent, "access_config_dir", str(d))
    monkeypatch.setattr(settings.agent, "access_registrations", str(reg))
    regs = Registrations(reg, d / "nguoi_dung.csv")
    regs.declare("Moi@DSHN.vn", "KHDA", "Người Mới")
    return d, regs


def _users(d):
    return load_policy(d, enabled=True).users


def test_approve_uses_declared_department_and_given_role(cfg, capsys):
    d, regs = cfg
    assert cli.main(["cho-duyet"]) == 0 and "moi@dshn.vn" in capsys.readouterr().out
    assert cli.main(["duyet", "moi@dshn.vn", "--vai-tro", "truong_phong"]) == 0
    row = _users(d)["moi@dshn.vn"]
    assert (row["phong"], row["vai_tro"]) == ("KHDA", "truong_phong")   # phòng lấy từ khai báo, không từ người duyệt gõ
    assert regs.get("moi@dshn.vn")["trang_thai"] == DA_DUYET
    assert cli.main(["duyet", "moi@dshn.vn"]) == 1, "đã duyệt rồi thì không duyệt lại (có thể đổi vai trò ngoài ý muốn)"


def test_unknown_role_or_missing_request_writes_nothing(cfg):
    d, regs = cfg
    assert cli.main(["duyet", "moi@dshn.vn", "--vai-tro", "sieu_quan_tri"]) == 1
    assert cli.main(["duyet", "khong@dshn.vn"]) == 1
    assert _users(d) == {} and regs.get("moi@dshn.vn")["trang_thai"] == CHO_DUYET


def test_reject_never_adds_user(cfg):
    d, regs = cfg
    assert cli.main(["tu-choi", "moi@dshn.vn", "--ly-do", "sai phòng"]) == 0
    assert _users(d) == {} and regs.get("moi@dshn.vn")["trang_thai"] == TU_CHOI
    assert cli.main(["duyet", "moi@dshn.vn"]) == 1, "đã từ chối thì không duyệt được bằng lệnh duyet"


@pytest.mark.parametrize("args", [
    ["them", "a@dshn.vn", "--phong", "KHONGCO", "--vai-tro", "nhan_vien"],
    ["them", "a@dshn.vn", "--phong", "VP", "--vai-tro", "khong_co"],
    ["them", "khong-phai-email", "--phong", "VP", "--vai-tro", "nhan_vien"],
])
def test_add_user_rejects_bad_department_role_or_email(cfg, args):
    d, _ = cfg
    assert cli.main(args) == 1 and _users(d) == {}


def test_add_user_directly(cfg, capsys):
    d, _ = cfg
    assert cli.main(["them", " QT@DSHN.vn ", "--phong", "vp", "--vai-tro", "quan_tri", "--ho-ten", "Quản trị"]) == 0
    assert _users(d)["qt@dshn.vn"]["phong"] == "VP"                      # email chữ thường, mã phòng chữ hoa
    assert cli.main(["danh-sach"]) == 0 and "Tổng: 1 người dùng" in capsys.readouterr().out


def test_broken_config_stops_before_writing(cfg):
    d, _ = cfg
    (d / "vai_tro.yaml").write_text("khong: [hop le", encoding="utf-8")
    assert cli.main(["duyet", "moi@dshn.vn"]) != 0
    assert (d / "nguoi_dung.csv").read_text(encoding="utf-8").count("\n") == 1
