-- Production-hardening migration for existing tblUserFaceDetail installations.
-- Safe to rerun.

IF NOT EXISTS (
    SELECT 1 FROM sys.sequences
    WHERE name = 'WorkRoomFaceUserIdSeq' AND SCHEMA_NAME(schema_id) = 'dbo'
)
BEGIN
    DECLARE @next_id INT = 1;

    IF OBJECT_ID('dbo.tblUserFaceDetail', 'U') IS NOT NULL
    BEGIN
        SELECT @next_id = ISNULL(MAX(TRY_CONVERT(INT, SUBSTRING(user_id, 3, 32))), 0) + 1
        FROM dbo.tblUserFaceDetail
        WHERE user_id LIKE 'FR%';
    END;

    DECLARE @sql NVARCHAR(MAX) =
        N'CREATE SEQUENCE dbo.WorkRoomFaceUserIdSeq AS INT START WITH '
        + CAST(@next_id AS NVARCHAR(20))
        + N' INCREMENT BY 1;';
    EXEC sp_executesql @sql;
END;

IF OBJECT_ID('dbo.tblUserFaceDetail', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.tblUserFaceDetail (
        UserFaceDetailID INT IDENTITY(1,1) PRIMARY KEY,
        user_id NVARCHAR(50) UNIQUE NOT NULL,
        filename NVARCHAR(255),
        original_path NVARCHAR(500),
        cropped_path NVARCHAR(500),
        user_dir NVARCHAR(500),
        embedding VARBINARY(2048) NOT NULL,
        embedding_dim INT NOT NULL CONSTRAINT DF_tblUserFaceDetail_embedding_dim DEFAULT 512,
        model_version NVARCHAR(100) NULL,
        image_hash CHAR(64) NULL,
        created_at DATETIME2 NOT NULL CONSTRAINT DF_tblUserFaceDetail_created_at DEFAULT SYSUTCDATETIME(),
        updated_at DATETIME2 NOT NULL CONSTRAINT DF_tblUserFaceDetail_updated_at DEFAULT SYSUTCDATETIME(),
        last_confidence FLOAT NULL,
        last_verified_at DATETIME2 NULL,
        CONSTRAINT CK_tblUserFaceDetail_embedding_dim CHECK (embedding_dim = 512),
        CONSTRAINT CK_tblUserFaceDetail_embedding_len CHECK (DATALENGTH(embedding) = 2048)
    );
END;

IF COL_LENGTH('dbo.tblUserFaceDetail', 'embedding_dim') IS NULL
    ALTER TABLE dbo.tblUserFaceDetail ADD embedding_dim INT NOT NULL
        CONSTRAINT DF_tblUserFaceDetail_embedding_dim DEFAULT 512;

IF COL_LENGTH('dbo.tblUserFaceDetail', 'model_version') IS NULL
    ALTER TABLE dbo.tblUserFaceDetail ADD model_version NVARCHAR(100) NULL;

IF COL_LENGTH('dbo.tblUserFaceDetail', 'image_hash') IS NULL
    ALTER TABLE dbo.tblUserFaceDetail ADD image_hash CHAR(64) NULL;

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_user_id')
    CREATE INDEX IX_tblUserFaceDetail_user_id ON dbo.tblUserFaceDetail(user_id);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_created_at')
    CREATE INDEX IX_tblUserFaceDetail_created_at ON dbo.tblUserFaceDetail(created_at);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_last_verified_at')
    CREATE INDEX IX_tblUserFaceDetail_last_verified_at ON dbo.tblUserFaceDetail(last_verified_at);

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_image_hash')
    CREATE INDEX IX_tblUserFaceDetail_image_hash ON dbo.tblUserFaceDetail(image_hash);
