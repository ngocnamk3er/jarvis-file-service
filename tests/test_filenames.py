"""A file whose name is not ASCII (most Vietnamese names) could not be uploaded: the raw name went into the object's
Content-Disposition metadata and MinIO refused the request (SignatureDoesNotMatch)."""

from urllib.parse import unquote

from app.storage import minio_client


def test_the_header_is_ascii_and_still_carries_the_real_name():
    for name in ("Quy chế chi tiêu nội bộ.pdf", 'a "quoted" name.txt', "back\\slash.md", "report.pdf", "研发.docx"):
        header = minio_client.content_disposition(name)
        assert header.isascii() and header.startswith("inline; filename=\"")
        assert unquote(header.split("filename*=UTF-8''", 1)[1]) == name
        assert header.split('filename="', 1)[1].split('"', 1)[0].count('"') == 0
    assert 'filename="report.pdf"' in minio_client.content_disposition("report.pdf")


def test_put_object_sends_only_the_ascii_header(monkeypatch):
    sent = {}

    class Client:
        def put_object(self, bucket, key, data, length, content_type, metadata):
            sent.update(metadata)

    monkeypatch.setattr(minio_client, "_client", Client())
    minio_client.put_object("u/1", b"x", "application/pdf", "Kế toán quý 3.pdf")
    assert sent["Content-Disposition"].isascii()
    assert "K%E1%BA%BF%20to%C3%A1n" in sent["Content-Disposition"]
