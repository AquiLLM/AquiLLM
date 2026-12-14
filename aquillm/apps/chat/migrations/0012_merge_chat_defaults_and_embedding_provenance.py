"""Join the independent conversation default and chunk provenance migrations."""

from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("apps_chat", "0010_wsconversation_skill_overrides_db_default"),
        ("apps_chat", "0011_conversationchunk_embedding_provenance"),
    ]

    operations = []
