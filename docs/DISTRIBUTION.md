# Publish an anonymous review copy

Publish only the files exported from this folder. **Do not push the development branch:** its earlier commits and other folders can identify the authors.

## Publishing when disk space is limited

A Git-only release branch avoids copying the model and result files. It contains the contents of `DATE/` at its root, with one anonymous commit and no parent history. Git reuses existing file objects locally.

In the development repository, use the prepared `date2027-anonymous` branch. Verify it before publishing:

```bash
git rev-list --count date2027-anonymous
git show -s --format='Author: %an <%ae>%nCommitter: %cn <%ce>%nParents: %P' date2027-anonymous
git ls-tree --name-only date2027-anonymous
```

The count must be **1**, both identities must be anonymous, and `Parents:` must be empty. The root must contain the artifact's `README.md`, `src/`, `reference/` and other release files, rather than the development repository's folders.

Push only that branch to an empty anonymous repository:

```bash
git -c push.followTags=false push YOUR_ANONYMOUS_REPOSITORY_URL date2027-anonymous:main
```

Do not use `--all` or `--mirror`, and do not push the development branch. You do not need to switch branches or create another local folder.

The release branch is a fixed snapshot. After changing the artifact, create a new release commit from the updated `DATE` tree before publishing again. Do not merge development commits into the anonymous branch.

The clean-folder workflow below remains useful when another disk has enough free space.

## 1. Export a clean folder

From the artifact directory, choose a new destination outside the development repository, on a disk with at least 2 GB free:

```bash
python scripts/verify_artifact.py
python scripts/export_artifact.py --directory /path/to/review-copy/OMUSA
```

Replace `/path/to/review-copy/OMUSA` with your destination. It must not already exist. The exporter checks available space before copying and removes incomplete output if copying fails. It copies only the files in `MANIFEST.json`. It excludes Git history, local settings, environments and generated results.

## 2. Create a new repository

```bash
cd /path/to/review-copy/OMUSA
python scripts/verify_artifact.py

git init -b main
git config --local user.name "Anonymous authors"
git config --local user.email "anonymous@example.invalid"
git config --local commit.gpgsign false
git add .
git commit -m "OMUSA DATE 2027 review artifact"

git log -1 --format='Author: %an <%ae>%nCommitter: %cn <%ce>'
git rev-list --count HEAD
```

Check that both identities are anonymous and that the history contains **one commit**. Never copy the original `.git` directory into this folder.

## 3. Upload the new repository

Create an empty repository through the anonymous review service or anonymous account you intend to use. Then replace `YOUR_ANONYMOUS_REPOSITORY_URL` below with its push URL:

```bash
git remote add origin YOUR_ANONYMOUS_REPOSITORY_URL
git push -u origin main
```

Anonymous commit names alone do not hide the hosting account. Use a review URL that does not reveal your personal account, institution or development repository. Open that URL while signed out and check that the README, figure and files are visible. Put that review URL in the submission, following the conference's submission instructions.

## Prefer a downloadable archive?

```bash
python scripts/export_artifact.py --out /path/to/omusa-date2027.tar.gz
```

This contains the same verified files under `OMUSA/`, with anonymous archive ownership. It includes no Git history. Use either the clean-folder workflow or the archive; you do not need both.

## What was checked here

The source, saved text records and figure were checked for author names, local home paths and the former project name. The PDF has no author metadata. The README preview is rendered from that PDF. Third-party license notices remain in place.

This prepares anonymous repository contents. The hosting account, review URL and any external submission metadata must also be anonymous.
