-- Production schema for WorkRoomFace.
-- Run this in the target SQL Server database before starting the API.

IF NOT EXISTS (
    SELECT 1 FROM sys.sequences
    WHERE name = 'WorkRoomFaceUserIdSeq' AND SCHEMA_NAME(schema_id) = 'dbo'
)
BEGIN
    CREATE SEQUENCE dbo.WorkRoomFaceUserIdSeq
        AS INT
        START WITH 1
        INCREMENT BY 1;
END;

IF NOT EXISTS (
    SELECT 1 FROM INFORMATION_SCHEMA.TABLES
    WHERE TABLE_NAME = 'tblUserFaceDetail'
)
BEGIN
    CREATE TABLE tblUserFaceDetail (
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

IF COL_LENGTH('tblUserFaceDetail', 'embedding_dim') IS NULL
    ALTER TABLE tblUserFaceDetail ADD embedding_dim INT NOT NULL
        CONSTRAINT DF_tblUserFaceDetail_embedding_dim DEFAULT 512;

IF COL_LENGTH('tblUserFaceDetail', 'model_version') IS NULL
    ALTER TABLE tblUserFaceDetail ADD model_version NVARCHAR(100) NULL;

IF COL_LENGTH('tblUserFaceDetail', 'image_hash') IS NULL
    ALTER TABLE tblUserFaceDetail ADD image_hash CHAR(64) NULL;

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_user_id'
)
    CREATE INDEX IX_tblUserFaceDetail_user_id ON tblUserFaceDetail(user_id);

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_created_at'
)
    CREATE INDEX IX_tblUserFaceDetail_created_at ON tblUserFaceDetail(created_at);

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_last_verified_at'
)
    CREATE INDEX IX_tblUserFaceDetail_last_verified_at ON tblUserFaceDetail(last_verified_at);

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes WHERE name = 'IX_tblUserFaceDetail_image_hash'
)
    CREATE INDEX IX_tblUserFaceDetail_image_hash ON tblUserFaceDetail(image_hash);

-- Optional legacy FaceUsers migration. Review before use.
/*
-- Migrate data from FaceUsers to tblUserFaceDetail (if the old table exists)
IF EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 'FaceUsers')
BEGIN
    INSERT INTO tblUserFaceDetail (
        user_id, filename, original_path, cropped_path, user_dir, 
        embedding, created_at, last_confidence, last_verified_at
    )
    SELECT 
        user_id, filename, original_path, cropped_path, user_dir,
        embedding, 
        ISNULL(created_at, GETDATE()) as created_at,
        last_confidence, last_verified_at
    FROM FaceUsers;
    
    PRINT 'Data migrated from FaceUsers to tblUserFaceDetail';
END
*/

